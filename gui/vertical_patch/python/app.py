from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .c_core import CCore
from .config import deep_update, load_config
from .openfoam_adapter import detect_openfoam, prepare_case
from .orchestrator import save_results, simulate
from .plotting import plot_history


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
BASE_CONFIG = load_config(PROJECT_ROOT / "configs" / "oc3_hywind.json")

try:
    CORE: CCore | None = CCore()
    CORE_ERROR = ""
except Exception as error:  # noqa: BLE001
    CORE = None
    CORE_ERROR = str(error)


class Handler(BaseHTTPRequestHandler):
    server_version = "FloatingWindFramework/0.1"

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path) -> None:
        resolved = path.resolve()
        root = PROJECT_ROOT.resolve()
        if not str(resolved).startswith(str(root)) or not resolved.is_file():
            self.send_error(404)
            return
        data = resolved.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type",
            mimetypes.guess_type(str(resolved))[0] or "application/octet-stream",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path == "/" or path == "/index.html":
            self._file(PROJECT_ROOT / "web" / "index.html")
            return
        if path == "/api/status":
            self._json(
                {
                    "core": {
                        "ok": CORE is not None,
                        "path": str(CORE.dll_path) if CORE else "",
                        "error": CORE_ERROR,
                    },
                    "openfoam": detect_openfoam(),
                    "python": sys.version,
                }
            )
            return
        if path.startswith("/results/"):
            self._file(RESULTS_DIR / path[len("/results/") :])
            return
        if path.startswith("/web/"):
            self._file(PROJECT_ROOT / path.lstrip("/"))
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._json({"error": "invalid JSON body"}, 400)
            return

        if path == "/api/run":
            if CORE is None:
                self._json({"error": f"C core unavailable: {CORE_ERROR}"}, 500)
                return
            overrides = body.get("config", body.get("overrides", body))
            config = deep_update(BASE_CONFIG, overrides)
            try:
                frame, summary = simulate(config, CORE)
                run_id = datetime.now().strftime("ui_%Y%m%d_%H%M%S")
                output = RESULTS_DIR / run_id
                save_results(frame, summary, output)
                plot_history(frame, output)
                summary["run_id"] = run_id
                self._json(
                    {
                        "summary": summary,
                        "plot_url": f"/results/{run_id}/time_series.png",
                        "csv_url": f"/results/{run_id}/time_history.csv",
                    }
                )
            except Exception as error:  # noqa: BLE001
                self._json({"error": str(error)}, 500)
            return

        if path == "/api/openfoam/prepare":
            try:
                wind_speed = float(body.get("wind_speed", 10.0))
                case_dir = PROJECT_ROOT / "openfoam_cases" / "channel_demo"
                result = prepare_case(case_dir, wind_speed)
                self._json(result)
            except Exception as error:  # noqa: BLE001
                self._json({"status": "FAILED", "error": str(error)}, 500)
            return

        self.send_error(404)

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.address_string()} - {format % args}")


def run_server(host: str, port: int, open_browser: bool) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"UI: {url}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Floating wind framework web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run_server(args.host, args.port, not args.no_browser)


if __name__ == "__main__":
    main()
