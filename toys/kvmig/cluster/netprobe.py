#!/usr/bin/env python3
"""Measure the link between node A and node B: round-trip latency, TCP throughput, and the
HTTP/TTFT floor of a vLLM server across the link. Stdlib only, no root.

  node B:  python3 cluster/netprobe.py server --port 5201
  node A:  python3 cluster/netprobe.py client --host <nodeB> --port 5201 --streams 1,4,8 \
               [--vllm-url http://<nodeB>:8000 --vllm-local http://localhost:8000] \
               [--kv-bytes-per-token 12288 --tokens 10000,100000] --out net.json

What it reports
  rtt          64-byte TCP ping-pong: min / median / p99 (ms)
  throughput   bulk TCP A->B and B->A with N parallel streams (Gbit/s)
  vllm         GET /v1/models and a 1-token completion, remote vs local (ms): the per-request
               network cost the harness pays when an agent runs on B
  kv_transfer  time to ship a KV cache of N tokens at the measured bandwidth (what a real KV copy
               would cost, vs. the shadow-prefill warming the replay uses)

Python tops out at a few Gbit/s per stream; with fast links compare against iperf3, e.g.
  apptainer exec docker://networkstatic/iperf3 iperf3 -s            (node B)
  apptainer exec docker://networkstatic/iperf3 iperf3 -c <nodeB> -P 8 -t 10 (node A)
"""
import argparse
import json
import multiprocessing as mp
import socket
import socketserver
import statistics
import struct
import time
import urllib.request

BUF = 4 << 20


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        chunk = s.recv(min(BUF, n - len(b)))
        if not chunk:
            raise ConnectionError("closed")
        b += chunk
    return bytes(b)


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        s = self.request
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        mode = recv_exact(s, 1)
        if mode == b"P":                      # ping-pong
            n = struct.unpack("!I", recv_exact(s, 4))[0]
            for _ in range(n):
                s.sendall(recv_exact(s, 64))
        elif mode == b"U":                    # upload: client sends for `secs`, we count
            total = 0
            while True:
                chunk = s.recv(BUF)
                if not chunk:
                    break
                total += len(chunk)
        elif mode == b"D":                    # download: we send for `secs`
            secs = struct.unpack("!d", recv_exact(s, 8))[0]
            payload = b"\0" * BUF
            end = time.time() + secs
            try:
                while time.time() < end:
                    s.sendall(payload)
            except OSError:
                pass


class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def ping(host, port, n):
    s = socket.create_connection((host, port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(b"P" + struct.pack("!I", n))
    msg, rtts = b"x" * 64, []
    for _ in range(n):
        t = time.perf_counter()
        s.sendall(msg)
        recv_exact(s, 64)
        rtts.append((time.perf_counter() - t) * 1e3)
    s.close()
    rtts.sort()
    return {"n": n, "min_ms": rtts[0], "median_ms": statistics.median(rtts),
            "p99_ms": rtts[int(0.99 * (n - 1))], "max_ms": rtts[-1]}


def _up(args):
    host, port, secs = args
    s = socket.create_connection((host, port))
    s.sendall(b"U")
    payload, sent = b"\0" * BUF, 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        s.sendall(payload)
        sent += len(payload)
    s.shutdown(socket.SHUT_WR)
    s.recv(1)
    return sent, time.perf_counter() - t0


def _down(args):
    host, port, secs = args
    s = socket.create_connection((host, port))
    s.sendall(b"D" + struct.pack("!d", secs))
    got = 0
    t0 = time.perf_counter()
    while True:
        chunk = s.recv(BUF)
        if not chunk:
            break
        got += len(chunk)
    return got, time.perf_counter() - t0


def throughput(host, port, streams, secs, direction):
    fn = _up if direction == "A->B" else _down
    with mp.Pool(streams) as pool:
        res = pool.map(fn, [(host, port, secs)] * streams)
    total = sum(b for b, _ in res)
    dur = max(d for _, d in res)
    return {"direction": direction, "streams": streams, "seconds": dur, "gbit_s": total * 8 / dur / 1e9}


def http_ms(url, body=None, n=30):
    out = []
    data = json.dumps(body).encode() if body else None
    for _ in range(n):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read()
        out.append((time.perf_counter() - t) * 1e3)
    out.sort()
    return {"median_ms": statistics.median(out), "p90_ms": out[int(0.9 * (n - 1))], "min_ms": out[0]}


def vllm_probe(url):
    url = url.rstrip("/")
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
        model = json.loads(r.read())["data"][0]["id"]
    return {"models_get": http_ms(url + "/v1/models"),
            "completion_1tok": http_ms(url + "/v1/completions",
                                       {"model": model, "prompt": [1000] * 16, "max_tokens": 1})}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("server")
    sv.add_argument("--port", type=int, default=5201)
    cl = sub.add_parser("client")
    cl.add_argument("--host", required=True)
    cl.add_argument("--port", type=int, default=5201)
    cl.add_argument("--pings", type=int, default=2000)
    cl.add_argument("--streams", default="1,4,8")
    cl.add_argument("--seconds", type=float, default=5)
    cl.add_argument("--vllm-url", help="vLLM on the remote node")
    cl.add_argument("--vllm-local", help="vLLM on this node, for comparison")
    cl.add_argument("--kv-bytes-per-token", type=int)
    cl.add_argument("--tokens", default="10000,50000,100000")
    cl.add_argument("--out")
    a = ap.parse_args()

    if a.cmd == "server":
        print(f"netprobe server on :{a.port}")
        Server(("0.0.0.0", a.port), Handler).serve_forever()
        return

    res = {"host": a.host, "rtt": ping(a.host, a.port, a.pings), "throughput": []}
    print(f"rtt   min {res['rtt']['min_ms']:.3f}  median {res['rtt']['median_ms']:.3f}  "
          f"p99 {res['rtt']['p99_ms']:.3f} ms")
    for n in [int(x) for x in a.streams.split(",")]:
        for d in ("A->B", "B->A"):
            t = throughput(a.host, a.port, n, a.seconds, d)
            res["throughput"].append(t)
            print(f"tcp   {d} streams={n:<2} {t['gbit_s']:.2f} Gbit/s")
    if a.vllm_url:
        res["vllm_remote"] = vllm_probe(a.vllm_url)
        print(f"vllm  remote: GET {res['vllm_remote']['models_get']['median_ms']:.2f} ms, "
              f"1-token completion {res['vllm_remote']['completion_1tok']['median_ms']:.2f} ms")
    if a.vllm_local:
        res["vllm_local"] = vllm_probe(a.vllm_local)
        print(f"vllm  local:  GET {res['vllm_local']['models_get']['median_ms']:.2f} ms, "
              f"1-token completion {res['vllm_local']['completion_1tok']['median_ms']:.2f} ms")
    if a.kv_bytes_per_token:
        bw = max(t["gbit_s"] for t in res["throughput"] if t["direction"] == "A->B") * 1e9 / 8
        res["kv_transfer"] = []
        for n in [int(x) for x in a.tokens.split(",")]:
            b = n * a.kv_bytes_per_token
            res["kv_transfer"].append({"tokens": n, "bytes": b, "seconds": b / bw})
            print(f"kv    {n:>8} tokens = {b / 1e9:.2f} GB -> {b / bw * 1e3:.0f} ms at {bw * 8 / 1e9:.2f} Gbit/s")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
