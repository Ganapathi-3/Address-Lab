"""Launch the two local services together. Ctrl+C stops both."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser

import httpx

ROOT = Path(__file__).resolve().parent
API_URL = "http://127.0.0.1:8000"
APP_URL = "http://127.0.0.1:8501"


def wait_for(proc, url):
    with httpx.Client(timeout=1, trust_env=False) as client:
        for _ in range(120):
            if proc.poll() is not None:
                raise SystemExit("Startup failed. Check the logs above and make sure ports 8000 and 8501 are free.")
            try:
                if client.get(url).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.5)
    raise SystemExit(f"Could not reach {url} within the startup window.")


def run(open_browser=False, trusted_project=None):
    services = []
    # Avoid opening an unrelated app if a previous launcher is still running.
    for port in (8000, 8501):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Port {port} is in use. Stop the previous app and try again.")
    if trusted_project:
        trusted_project = trusted_project.resolve()
        if not (trusted_project / "best_model" / "classifier.joblib").is_file():
            raise SystemExit("Select the project folder that contains best_model/classifier.joblib.")
        print("Using the trusted local pipeline. Keep its files outside the demo folder.", flush=True)

    def start(*args):
        env = dict(os.environ, API_URL=API_URL, DOCS_URL=API_URL + "/docs", PYTHONDONTWRITEBYTECODE="1")
        env.pop("ADDRESSLAB_TRUSTED_PROJECT", None)
        if args[0] == "uvicorn" and trusted_project:
            env["ADDRESSLAB_TRUSTED_PROJECT"] = str(trusted_project)
        process = subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT, env=env)
        services.append(process)
        return process

    try:
        api = start("uvicorn", "addresslab.api:app", "--host", "127.0.0.1", "--port", "8000")
        wait_for(api, API_URL + "/health")
        ui = start("streamlit", "run", "dashboard.py", "--server.address=127.0.0.1",
                   "--server.port=8501", "--server.headless=true")
        wait_for(ui, APP_URL + "/_stcore/health")
        print(f"\nDashboard  {APP_URL}\nAPI docs   {API_URL}/docs\nPress Ctrl+C to stop.\n", flush=True)
        if open_browser:
            webbrowser.open(APP_URL)
        while all(p.poll() is None for p in services):
            time.sleep(0.5)
        raise SystemExit("One of the services stopped.")
    except KeyboardInterrupt:
        print("\nStopping Address Lab.")
    finally:
        for service in reversed(services):
            if service.poll() is None:
                service.terminate()
                try:
                    service.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    service.kill()
                    service.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="Open the dashboard in your default browser")
    parser.add_argument("--trusted-project", type=Path,
                        help="Use your own local project. Its Python code and joblib file must be trusted.")
    options = parser.parse_args()
    run(options.open, options.trusted_project)
