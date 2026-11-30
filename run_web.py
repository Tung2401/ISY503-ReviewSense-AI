"""Start the local ReviewSense AI server with one command."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    os.chdir(ROOT)
    # Keep machine-specific allowed origins in .streamlit/config.toml.
    # Never disable CORS/XSRF checks or bind the app publicly.
    print("ReviewSense AI: http://127.0.0.1:8501", flush=True)
    print("Workbench: open your existing authenticated /proxy/8501/ URL.", flush=True)
    print("Keep this terminal open. Press Ctrl+C to stop the server.", flush=True)
    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", "webapp/app.py",
        "--server.address=127.0.0.1",
        "--server.port=8501",
        "--server.headless=true",
        "--server.enableCORS=true",
        "--server.enableXsrfProtection=true",
        "--server.enableWebsocketCompression=false",
        "--browser.gatherUsageStats=false",
    ])


if __name__ == "__main__":
    main()
