#!/usr/bin/env python3
"""
One command to start everything.

    python dev.py

What it does, in order:
  1. checks your Python version and installed packages
  2. builds the demo model if models/demo.joblib is missing
  3. installs frontend/node_modules if missing
  4. starts Flask on :5000
  5. starts Vite on :5173
  6. opens your browser when Vite is ready
  7. shuts both down cleanly on Ctrl+C

If a step fails it tells you exactly what to run.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
DEMO_MODEL = ROOT / "models" / "demo.joblib"

BACKEND_PORT = 5000
FRONTEND_PORT = 5173

REQUIRED = ["flask", "flask_cors", "yaml", "numpy", "sklearn", "PIL", "joblib"]


def say(msg: str) -> None:
    print(msg, flush=True)


def fail(msg: str, hint: str = "") -> None:
    print(f"\n[ERROR] {msg}", file=sys.stderr)
    if hint:
        print(f"\nFix it with:\n  {hint}\n", file=sys.stderr)
    sys.exit(1)


def check_python() -> None:
    if sys.version_info < (3, 9):
        fail(f"Python {sys.version_info.major}.{sys.version_info.minor} is too old.",
             "Install Python 3.11 or 3.12 from python.org")
    say(f"[ok] Python {sys.version_info.major}.{sys.version_info.minor}")


def check_packages() -> None:
    missing = []
    for mod in REQUIRED:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        fail(f"missing Python packages: {', '.join(missing)}",
             f"{Path(sys.executable).parent / 'pip'} install -r backend/requirements.txt")
    say("[ok] Python packages present")


def check_node() -> None:
    if shutil.which("npm") is None:
        fail("npm was not found.", "Install Node.js LTS from nodejs.org, then restart your terminal")
    say("[ok] npm present")


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def ensure_demo_model() -> None:
    if DEMO_MODEL.exists():
        say("[ok] demo model found")
        return
    say("[..] building demo model (first run only)")
    r = subprocess.run([sys.executable, "-m", "src.make_demo_model",
                        "--out", str(DEMO_MODEL)], cwd=ROOT)
    if r.returncode != 0:
        fail("could not build the demo model", "python -m src.make_demo_model")
    say("[ok] demo model ready")


def ensure_node_modules() -> None:
    if (FRONTEND / "node_modules").is_dir():
        say("[ok] frontend dependencies installed")
        return
    say("[..] installing frontend dependencies (first run only, ~1 min)")
    r = subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=FRONTEND)
    if r.returncode != 0:
        fail("npm install failed", "cd frontend && npm install")


def wait_for(url: str, timeout: float = 60.0) -> bool:
    import urllib.error
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.6):
                return True
        except urllib.error.HTTPError:
            return True  # a response (even 404) means the server is up
        except Exception:  # noqa: BLE001
            time.sleep(0.4)
    return False


def main() -> int:
    say("\n=== Lung screening assistant: dev launcher ===\n")

    check_only = "--check" in sys.argv
    no_browser = "--no-browser" in sys.argv or check_only

    check_python()
    check_packages()
    check_node()

    if not port_free(BACKEND_PORT):
        fail(f"port {BACKEND_PORT} is already in use.",
             "close the other server, or change BACKEND_PORT in dev.py and vite.config.js")
    if not port_free(FRONTEND_PORT):
        fail(f"port {FRONTEND_PORT} is already in use.",
             "close the other app using that port")

    ensure_demo_model()
    ensure_node_modules()

    env = os.environ.copy()
    env.setdefault("MODEL_PATH", "models/demo.joblib")
    env.setdefault("FLASK_ENV", "development")
    env.setdefault("PYTHONUNBUFFERED", "1")

    say("\n[..] starting backend on http://127.0.0.1:%d" % BACKEND_PORT)
    backend = subprocess.Popen(
        [sys.executable, "-m", "flask", "--app", "run:app", "run",
         "--port", str(BACKEND_PORT), "--host", "127.0.0.1"],
        cwd=BACKEND, env=env,
    )

    if not wait_for(f"http://127.0.0.1:{BACKEND_PORT}/api/health", timeout=30):
        backend.terminate()
        fail("backend did not start.",
             "cd backend && python -m flask --app run:app run")

    say("[ok] backend up → http://127.0.0.1:%d/api/health" % BACKEND_PORT)

    say("[..] starting frontend on http://127.0.0.1:%d" % FRONTEND_PORT)
    frontend = subprocess.Popen(
        ["npm.cmd", "run", "dev", "--", "--port", str(FRONTEND_PORT), "--strictPort"],
        cwd=FRONTEND, env=env,
    )

    if not wait_for(f"http://127.0.0.1:{FRONTEND_PORT}", timeout=45):
        frontend.terminate()
        backend.terminate()
        fail("frontend did not start.", "cd frontend && npm run dev")

    url = f"http://127.0.0.1:{FRONTEND_PORT}"
    say(f"\n[ok] frontend up → {url}")

    if check_only:
        say("\n[check] both servers started successfully.")
        for proc in (frontend, backend):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        say("[check] stopped cleanly. Everything works.")
        return 0

    say("\nOpening your browser...\n")
    say("Press Ctrl+C to stop everything.\n")

    def open_later():
        time.sleep(1.0)
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass

    if not no_browser:
        threading.Thread(target=open_later, daemon=True).start()

    try:
        while True:
            if backend.poll() is not None:
                say("\n[!] backend stopped.")
                break
            if frontend.poll() is not None:
                say("\n[!] frontend stopped.")
                break
            time.sleep(0.8)
    except KeyboardInterrupt:
        say("\n\nShutting down...")

    for proc in (frontend, backend):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    say("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
