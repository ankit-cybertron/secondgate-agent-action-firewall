"""Stdlib-only local server. Run: python3 -m app.server [port]"""
import json
import sys
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .engine import RecoveryService, evaluate_arms
from .evaluation import ablation, evaluate_dataset, sensitivity

ROOT = Path(__file__).resolve().parent.parent
service = RecoveryService()
lock = threading.Lock()


def _bounded_int(query, name, default, lo, hi):
    try:
        return max(lo, min(hi, int(query.get(name, [default])[0])))
    except (TypeError, ValueError):
        return default


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path, query = parsed.path, parse_qs(parsed.query)
        n = _bounded_int(query, "n", 600, 10, 5000)
        seed = _bounded_int(query, "seed", 42, 0, 10**9)
        if path in ("/", "/index.html"):
            data = (ROOT / "static" / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/scenarios":
            with lock:
                self._json([asdict(e) for e in service.events.values()])
        elif path == "/api/metrics":
            with lock:
                self._json(service.metrics())
        elif path == "/api/ledger":
            with lock:
                self._json(service.ledger.snapshot())
        elif path == "/api/audit":
            with lock:
                self._json(service.audit.entries)
        elif path == "/api/evaluation":
            self._json(evaluate_arms())
        elif path == "/api/dataset-evaluation":
            self._json(evaluate_dataset(n=n, seed=seed))
        elif path == "/api/ablation":
            self._json(ablation(n=n, seed=seed))
        elif path == "/api/sensitivity":
            self._json(sensitivity(n=n, seed=seed))
        elif path == "/api/results":
            with lock:
                self._json(list(service.results.values()))
        elif path == "/api/export":
            with lock:
                self._json({
                    "metrics": service.metrics(),
                    "results": list(service.results.values()),
                    "audit_jsonl": service.audit.export_jsonl(),
                    "audit_chain_valid": service.audit.verify_chain(),
                    "dataset_evaluation": evaluate_dataset(n=n, seed=seed),
                })
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 65536:
                return self._json({"error": "payload too large"}, 413)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                return self._json({"error": "JSON object required"}, 400)
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "invalid JSON"}, 400)
        try:
            with lock:
                if path == "/api/run":
                    event_id = payload.get("event_id")
                    if not isinstance(event_id, str) or event_id not in service.events:
                        return self._json({"error": "unknown event"}, 404)
                    self._json(service.run(event_id))
                elif path == "/api/run-all":
                    self._json({"results": service.run_all(),
                                "metrics": service.metrics()})
                elif path == "/api/reset":
                    service.reset()
                    self._json({"ok": True})
                else:
                    self._json({"error": "not found"}, 404)
        except Exception as exc:  # keep local demo server alive, report plainly
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Payment Recovery + Agent Guardrail: http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
