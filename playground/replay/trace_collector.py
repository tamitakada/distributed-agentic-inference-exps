"""Receive vLLM's per-request traces and write each request's queue and prefill times (VLLM_TRACE=1).

Usage (run_experiment.sh starts one per instance when VLLM_TRACE=1; it runs inside the vLLM container,
which has the OpenTelemetry packages):
    python3 replay/trace_collector.py --port 9100 --out results/run1/traces_8100.jsonl

vLLM started with --otlp-traces-endpoint http://127.0.0.1:<port>/v1/traces (launch_vllm.sh does this when
VLLM_TRACE=1) sends, for every request that finishes, one OpenTelemetry span "llm_request" over OTLP/HTTP
(protobuf). This writes one JSON line per such span:
  request_id      the replay's request id (from vLLM's "cmpl-<X-Request-Id>-<n>"), to join with calls.jsonl
  arrival         when vLLM received the request (Unix seconds)
  queue_s         from entering vLLM's scheduler queue until it was first scheduled to run (includes
                  waiting for its cached KV to load from the CPU tier or pool, and for KV room)
  prefill_s       from first scheduled until its first token (the prefill, and anything run with it)
  ttft_s, decode_s, e2e_s   time to first token since arrival, first to last token, arrival to finish
  prefill_start   arrival + ttft_s - prefill_s: when its prefill started (Unix seconds)
  prompt_tokens, completion_tokens
If a request was preempted, prefill_s still counts from its first scheduling (vLLM ignores later ones).
Aborted requests (e.g. cut at the end of a run) may send no span.
"""
import argparse
import gzip
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (ExportTraceServiceRequest,
                                                                       ExportTraceServiceResponse)

FIELDS = {"gen_ai.request.id": "vllm_request_id", "gen_ai.latency.time_in_queue": "queue_s",
          "gen_ai.latency.time_in_model_prefill": "prefill_s", "gen_ai.latency.time_to_first_token": "ttft_s",
          "gen_ai.latency.time_in_model_decode": "decode_s", "gen_ai.latency.e2e": "e2e_s",
          "gen_ai.usage.prompt_tokens": "prompt_tokens", "gen_ai.usage.completion_tokens": "completion_tokens"}


def value(any_value):
    return getattr(any_value, any_value.WhichOneof("value")) if any_value.WhichOneof("value") else None


def records(body):
    """The llm_request spans of one OTLP export, as dicts (see the module docstring)."""
    export = ExportTraceServiceRequest()
    export.ParseFromString(body)
    for resource_spans in export.resource_spans:
        for scope_spans in resource_spans.scope_spans:
            for span in scope_spans.spans:
                if span.name != "llm_request":
                    continue
                r = {FIELDS[kv.key]: value(kv.value) for kv in span.attributes if kv.key in FIELDS}
                r["arrival"] = span.start_time_unix_nano / 1e9
                vllm_id = r.get("vllm_request_id", "")
                m = re.fullmatch(r"cmpl-(.*)-\d+", vllm_id)
                r["request_id"] = m.group(1) if m else vllm_id
                if r.get("ttft_s") is not None and r.get("prefill_s") is not None:
                    r["prefill_start"] = r["arrival"] + r["ttft_s"] - r["prefill_s"]
                yield r


def visible(pid):
    try:
        os.kill(pid, 0)   # signal 0: only checks that the process exists
    except ProcessLookupError:
        return False
    except PermissionError:   # exists, owned by someone else
        pass
    return True


def serve(port, out_path, watch_pid=None):
    out = open(out_path, "a", buffering=1)
    if watch_pid is not None and not visible(watch_pid):   # e.g. a container with its own process IDs
        print(f"trace_collector.py: process {watch_pid} is not visible here; running until stopped "
              f"(./cleanup.sh stops it)", file=sys.stderr)
        watch_pid = None
    if watch_pid is not None:   # stop once that process has ended (killing apptainer may not stop this)
        def watch():
            while True:
                time.sleep(2)
                try:
                    os.kill(watch_pid, 0)
                except ProcessLookupError:
                    os._exit(0)
                except PermissionError:
                    pass
        threading.Thread(target=watch, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            for r in records(body):
                out.write(json.dumps(r) + "\n")
            reply = ExportTraceServiceResponse().SerializeToString()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):   # (quiet)
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        print(f"trace_collector.py: receiving vLLM's traces on port {port}, writing {out_path}", file=sys.stderr)
    except OSError as e:
        raise SystemExit(f"trace_collector.py: cannot listen on port {port} ({e.strerror}). An earlier collector "
                         f"still running? ./cleanup.sh stops it. Another program on that port? Set "
                         f"VLLM_TRACE_PORT_OFFSET (the same for launch_vllm.sh and run_experiment.sh).")
    server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, required=True, help="where vLLM sends its traces")
    p.add_argument("--out", required=True, help="JSON lines file to append to")
    p.add_argument("--watch-pid", type=int, help="exit once this process has ended")
    a = p.parse_args()
    serve(a.port, a.out, a.watch_pid)
