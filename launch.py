"""Start the local app and open the browser only after the server is ready."""
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
URL = "http://localhost:8501"


def ready():
    try:
        with urllib.request.urlopen(URL + "/_stcore/health", timeout=1) as response:
            return response.read() == b"ok"
    except Exception:
        return False


if __name__ == "__main__":
    if ready():
        print("An app is already running on port 8501. Opening it.")
        webbrowser.open(URL)
        sys.exit(0)
    child = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1", "--server.port", "8501"], cwd=ROOT)
    try:
        for _ in range(120):
            if child.poll() is not None:
                raise RuntimeError("The app server stopped before startup. See the error above.")
            if ready():
                webbrowser.open(URL)
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("App startup timed out.")
        print("PulseGuard is running. Keep this window open. Press Ctrl+C to stop.")
        child.wait()
    except KeyboardInterrupt:
        print("Stopping PulseGuard.")
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
