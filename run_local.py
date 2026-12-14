"""Start Seq-Sight locally with one command: the API, then the Streamlit app, then your browser.

    python run_local.py          (Windows: just double-click run_local.bat)

Works from any folder: it always runs from the project root, so "No module named api" cannot happen.
Press Ctrl+C in this window to stop both.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API_PORT = int(os.getenv("API_PORT", "8000"))
UI_PORT = int(os.getenv("UI_PORT", "8501"))


def load_dotenv() -> None:
    """Read KEY=VALUE lines from .env if it exists (DATABASE_URL etc.)."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))


def wait_for(url: str, seconds: int) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(1)
    return False


def main() -> None:
    load_dotenv()
    env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "API_URL": os.environ.get("API_URL", f"http://localhost:{API_PORT}")}
    if not os.environ.get("DATABASE_URL"):
        print("Note: no DATABASE_URL in .env, so predictions are kept in memory (fine for trying it out).")

    print(f"Starting the API on http://localhost:{API_PORT} ...")
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(API_PORT)],
                           cwd=ROOT, env=env)
    ui = None
    try:
        if not wait_for(f"http://localhost:{API_PORT}/healthz", 120):
            print("The API did not start. Scroll up for the error message.")
            return
        print(f"API ready. Starting the app on http://localhost:{UI_PORT} ...")
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "app.py"),
                               "--server.port", str(UI_PORT), "--server.headless", "true",
                               "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env)
        if wait_for(f"http://localhost:{UI_PORT}", 60):
            if not os.getenv("NO_BROWSER"):
                webbrowser.open(f"http://localhost:{UI_PORT}")
            print(f"\nSeq-Sight is running:\n  App:      http://localhost:{UI_PORT}\n"
                  f"  API docs: http://localhost:{API_PORT}/docs\nPress Ctrl+C to stop.\n")
        ui.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in (ui, api):
            if p and p.poll() is None:
                p.terminate()
        print("Stopped.")


if __name__ == "__main__":
    main()
