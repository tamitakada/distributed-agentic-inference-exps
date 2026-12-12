"""Tests of the optional per-request tracing (VLLM_TRACE=1; no GPU, no vLLM):

    python3 tests/test_tracing.py -v

- replay/trace_collector.py, fed by the same OpenTelemetry OTLP/HTTP exporter vLLM uses, with spans like
  vLLM's "llm_request" (needs the opentelemetry packages, as in the vLLM container; skipped otherwise);
- launch_vllm.sh with a stand-in apptainer: VLLM_TRACE=1 adds the trace endpoint (port + 20000, or
  + VLLM_TRACE_PORT_OFFSET) and the
  OTLP protocol, and without it nothing changes.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLLECTOR = os.path.join(ROOT, "replay", "trace_collector.py")
try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    HAVE_OTEL = True
except ImportError:
    HAVE_OTEL = False


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(HAVE_OTEL, "needs opentelemetry-sdk and opentelemetry-exporter-otlp (as in the vLLM container)")
class CollectorTests(unittest.TestCase):
    def test_each_finished_request_becomes_one_line_with_its_prefill_start(self):
        out = os.path.join(tempfile.mkdtemp(), "traces.jsonl")
        port = free_port()
        collector = subprocess.Popen([sys.executable, COLLECTOR, "--port", str(port), "--out", out])
        try:
            time.sleep(1.0)
            provider = TracerProvider()   # (as vLLM: OTLP/HTTP protobuf, batched)
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"http://127.0.0.1:{port}/v1/traces")))
            tracer = provider.get_tracer("vllm.llm_engine")
            arrival = 1_796_771_883.5
            for i, (queue, prefill, ttft) in enumerate([(30.0, 12.5, 43.0), (0.1, 0.4, 0.6)]):
                span = tracer.start_span("llm_request", start_time=int((arrival + i) * 1e9), attributes={
                    "gen_ai.request.id": f"cmpl-s{i}-t0-main-c0-abc123-0", "gen_ai.latency.time_in_queue": queue,
                    "gen_ai.latency.time_in_model_prefill": prefill, "gen_ai.latency.time_to_first_token": ttft,
                    "gen_ai.latency.time_in_model_decode": 5.0, "gen_ai.latency.e2e": ttft + 5.0,
                    "gen_ai.usage.prompt_tokens": 120_000, "gen_ai.usage.completion_tokens": 300})
                span.end()
            tracer.start_span("something_else").end()   # (not a request: left out)
            provider.force_flush()
            provider.shutdown()
            time.sleep(0.5)
        finally:
            collector.terminate()
        with open(out) as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual([r["request_id"] for r in rows], ["s0-t0-main-c0-abc123", "s1-t0-main-c0-abc123"])
        first = rows[0]
        self.assertAlmostEqual(first["arrival"], arrival, places=3)
        self.assertEqual((first["queue_s"], first["prefill_s"], first["ttft_s"]), (30.0, 12.5, 43.0))
        self.assertAlmostEqual(first["prefill_start"], arrival + 43.0 - 12.5, places=3)
        self.assertEqual((first["prompt_tokens"], first["completion_tokens"]), (120_000, 300))

    def test_a_watched_process_it_cannot_see_is_ignored(self):
        out = os.path.join(tempfile.mkdtemp(), "traces.jsonl")
        collector = subprocess.Popen([sys.executable, COLLECTOR, "--port", str(free_port()), "--out", out,
                                      "--watch-pid", "999999999"], stderr=subprocess.PIPE, text=True)
        time.sleep(4)
        alive = collector.poll() is None
        collector.terminate()
        self.assertTrue(alive, "it keeps running (until stopped) instead of exiting at once")
        self.assertIn("not visible here", collector.communicate()[1])

    def test_it_exits_once_the_watched_process_has_ended(self):
        out = os.path.join(tempfile.mkdtemp(), "traces.jsonl")
        watched = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
        collector = subprocess.Popen([sys.executable, COLLECTOR, "--port", str(free_port()), "--out", out,
                                      "--watch-pid", str(watched.pid)])
        watched.wait()
        self.assertEqual(collector.wait(timeout=10), 0)


def clean_environment():
    """This environment without the settings launch_vllm.sh reads, so what the caller's shell exports (e.g.
    VLLM_TRACE=1, KV_* or VLLM_ARGS) cannot change what a test launches."""
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("VLLM_", "KV_", "HF_")) and k not in ("MODEL", "MAX_MODEL_LEN", "SIF")}


class LaunchTests(unittest.TestCase):
    """launch_vllm.sh with a stand-in `apptainer` that records its arguments and exits (so the script then
    reports that vLLM exited, which is fine here)."""

    def launch(self, **env):
        work = tempfile.mkdtemp()
        os.makedirs(os.path.join(work, "bin"))
        fake = os.path.join(work, "bin", "apptainer")
        with open(fake, "w") as f:
            f.write('#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$ARGS_FILE"\n')
        os.chmod(fake, 0o755)
        args_file = os.path.join(work, "args")
        full = {**clean_environment(), "PATH": f"{work}/bin:{os.environ['PATH']}", "ARGS_FILE": args_file, "SIF": "x.sif",
                **env}
        subprocess.run(["bash", os.path.join(ROOT, "launch_vllm.sh"), "GPU-test", "8100"], cwd=work, env=full,
                       capture_output=True, text=True, timeout=60)
        with open(args_file) as f:
            return f.read().split("\0")[:-1]

    def test_tracing_adds_the_endpoint_and_protocol(self):
        args = self.launch(VLLM_TRACE="1")
        self.assertEqual(args[args.index("--otlp-traces-endpoint") + 1], "http://127.0.0.1:28100/v1/traces")
        self.assertIn("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf", args)
        args = self.launch(VLLM_TRACE="1", VLLM_TRACE_PORT_OFFSET="5000")
        self.assertEqual(args[args.index("--otlp-traces-endpoint") + 1], "http://127.0.0.1:13100/v1/traces")

    def test_a_taken_port_gives_a_clear_message(self):
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            if not HAVE_OTEL:
                self.skipTest("needs the opentelemetry packages")
            result = subprocess.run([sys.executable, COLLECTOR, "--port", str(busy.getsockname()[1]), "--out",
                                     os.path.join(tempfile.mkdtemp(), "t.jsonl")], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("VLLM_TRACE_PORT_OFFSET", result.stderr)

    def test_without_it_nothing_changes(self):
        for env in ({}, {"VLLM_TRACE": "0"}):
            args = self.launch(**env)
            self.assertNotIn("--otlp-traces-endpoint", args)
            self.assertFalse(any("OTEL_" in a for a in args))
            self.assertIn("serve", args)


if __name__ == "__main__":
    unittest.main()
