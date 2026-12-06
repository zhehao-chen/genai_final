"""
Tiny local HTTP server that wraps the SemIf decision model.

Why a separate process?
  SemIf (and llama-cpp-python) is installed in the SemIf repo's own virtualenv
  (Python 3.12), while the chatbot runs in this project's virtualenv. Loading the
  4B GGUF model also takes a while, so we load it ONCE here and let the
  Streamlit app call it over HTTP for every decision.

Copied from HW7 (the Copilot's evidence check, experiment D, calls /decide). Added here:
--gpu-layers N offloads N layers (-1 = all) to the GPU (Metal on Apple silicon). SemIf's
reference setting is CPU-only (N = 0); the experiment was run with -1 for speed.
Run it with the SemIf virtualenv's Python (SEMIF_ROOT points to the SemIf-OpenJev checkout):

    ~/Desktop/SemIf-OpenJev/.venv/bin/python semif_server.py

Endpoints:
    GET  /health  -> {"ok": true, "model": {...}}
    POST /decide  -> body: {"state": ..., "question": "...", "options": [{"id", "description"}, ...]}
                     returns: {"choice": "<option id>", "probabilities": {"<id>": p, ...}, "seconds": t}
"""
import argparse
import itertools
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SEMIF_ROOT = Path(os.getenv("SEMIF_ROOT", Path.home() / "Desktop" / "SemIf-OpenJev"))
# Make the SemIf package importable even if its editable-install .pth file is skipped
sys.path.insert(0, str(SEMIF_ROOT / "src"))

from semif_phase1 import llamacpp_backend  # noqa: E402
from semif_phase1.core import validate_row  # noqa: E402

DEFAULT_GGUF = SEMIF_ROOT / "models" / "Qwen_Qwen3.5-4B-Q4_K_M.gguf"
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # Same pinned revision used in class


def build_handler(model, tokenizer, metadata, max_tokens):
    lock = threading.Lock()   # The llama.cpp backend owns ONE stateful context: score serially
    counter = itertools.count(1)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": metadata})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/decide":
                self._send(404, {"error": "not found"})
                return
            try:
                row = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                row.setdefault("id", f"req-{next(counter)}")
                validate_row(row)
                started = time.perf_counter()
                with lock:
                    result = llamacpp_backend.score(model, tokenizer, row, metadata, max_tokens)
                probs = dict(zip(result["option_ids"], result["probabilities"]))
                self._send(200, {
                    "choice": max(probs, key=probs.get),
                    "probabilities": probs,
                    "input_tokens": result["input_tokens"],
                    "seconds": round(time.perf_counter() - started, 3),
                })
            except Exception as error:  # Report bad requests back to the caller instead of crashing
                self._send(400, {"error": str(error)})

        def log_message(self, fmt, *args):  # Keep the console quiet except for one line per request
            print(f"[semif] {self.address_string()} {fmt % args}")

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Serve SemIf decisions over HTTP")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default: all cores)")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=0,
                        help="Layers to offload to the GPU (-1 = all). Default 0 = SemIf's CPU reference setting.")
    args = parser.parse_args()

    if args.gpu_layers:
        # SemIf hard-codes n_gpu_layers = 0 in a helper; wrap it instead of editing the SemIf repo.
        cpu_params = llamacpp_backend._cpu_model_params

        def gpu_params(library):
            params = cpu_params(library)
            params.n_gpu_layers = args.gpu_layers
            return params
        llamacpp_backend._cpu_model_params = gpu_params

    print(f"Loading {args.gguf.name} ...")
    model, tokenizer, metadata = llamacpp_backend.load_model(
        MODEL, REVISION, args.gguf, threads=args.threads, context_tokens=args.max_tokens)
    metadata["n_gpu_layers"] = args.gpu_layers
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 build_handler(model, tokenizer, metadata, args.max_tokens))
    print(f"SemIf decision server ready on http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
