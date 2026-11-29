#!/usr/bin/env python3
"""
Cache-cold bulk transfer tool (replaces iperf3 in the sweep).

Both ends stream data through a large in-memory buffer (default 8 GiB, far
bigger than the CPU's L3 cache), so every byte sent is read from DRAM and
every byte received is written to DRAM, as in a real transfer.

Receiver:  python3 bigbuf.py server
Sender:    python3 bigbuf.py sweep <receiver_ip> <label>
"""
import os, socket, struct, sys, time

PORT = 5301
BUF_BYTES = 8 * 2**30          # 8 GiB working buffer on each node
CHUNK = 4 * 2**20              # 4 MiB per send/recv call
REPS = 5
PAUSE_S = 15
UNITS = {"M": 2**20, "G": 2**30}
SIZES = ["50M", "100M", "250M", "500M", "1G", "2500M", "5G",
         "10G", "25G", "50G", "100G", "200G"]


def make_buffer():
    """Allocate the big buffer and fill it with random data (touches every page)."""
    print(f"Allocating and filling {BUF_BYTES / 2**30:.0f} GiB buffer...", flush=True)
    buf = bytearray(BUF_BYTES)
    block = os.urandom(64 * 2**20)
    for off in range(0, BUF_BYTES, len(block)):
        end = min(off + len(block), BUF_BYTES)
        buf[off:end] = block[: end - off]
    print("Buffer ready.", flush=True)
    return memoryview(buf)


def tcp_info(sock):
    """Return (total retransmitted segments, smoothed RTT in microseconds)."""
    info = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 256)
    rtt_us = struct.unpack_from("I", info, 68)[0]
    total_retrans = struct.unpack_from("I", info, 100)[0]
    return total_retrans, rtt_us


def server():
    view = make_buffer()
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("0.0.0.0", PORT))
    ls.listen(1)
    print(f"Listening on port {PORT}", flush=True)
    pos = 0
    while True:
        conn, addr = ls.accept()
        with conn:
            header = b""
            while len(header) < 8:
                part = conn.recv(8 - len(header))
                if not part:
                    break
                header += part
            if len(header) < 8:
                continue
            total = struct.unpack("!Q", header)[0]
            got = 0
            while got < total:
                want = min(CHUNK, total - got, BUF_BYTES - pos)
                n = conn.recv_into(view[pos : pos + want], want)
                if n == 0:
                    break
                got += n
                pos = (pos + n) % BUF_BYTES
            conn.sendall(b"\x01")          # ack: everything arrived
            print(f"received {got} bytes from {addr[0]}", flush=True)


def send_once(view, rx, total, start_pos):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, b"bbr")
    t0 = time.time()
    s.connect((rx, PORT))
    s.sendall(struct.pack("!Q", total))
    sent, pos = 0, start_pos
    while sent < total:
        n = min(CHUNK, total - sent, BUF_BYTES - pos)
        s.sendall(view[pos : pos + n])
        sent += n
        pos = (pos + n) % BUF_BYTES
    s.recv(1)                              # wait for receiver's ack
    t1 = time.time()
    retrans, rtt_us = tcp_info(s)
    s.close()
    return t0, t1, retrans, rtt_us, pos


def sweep(rx, label):
    view = make_buffer()
    out = open(f"times_{label}.csv", "w")
    out.write("size,rep,bytes,t_start,t_end,seconds,gbps,retrans,rtt_us\n")
    pos = 0
    time.sleep(PAUSE_S)                    # let power settle after the buffer fill
    for size in SIZES:
        total = int(size[:-1]) * UNITS[size[-1]]
        for rep in range(1, REPS + 1):
            t0, t1, retrans, rtt_us, pos = send_once(view, rx, total, pos)
            secs = t1 - t0
            gbps = total * 8 / secs / 1e9
            out.write(f"{size},{rep},{total},{t0:.6f},{t1:.6f},{secs:.6f},"
                      f"{gbps:.3f},{retrans},{rtt_us}\n")
            out.flush()
            print(f"{size} rep {rep}: {secs:.2f} s, {gbps:.2f} Gbps, "
                  f"{retrans} retrans", flush=True)
            time.sleep(PAUSE_S)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "server":
        server()
    elif len(sys.argv) == 4 and sys.argv[1] == "sweep":
        sweep(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        sys.exit(1)
