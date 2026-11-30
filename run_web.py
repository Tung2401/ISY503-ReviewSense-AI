"""Start ReviewSense AI and print the local or authenticated Workbench URL."""
import os
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
PORT = 8501


def workbench_urls():
    """Read allowed Workbench origins from the existing local Streamlit config."""
    config_path = ROOT / ".streamlit" / "config.toml"
    if not config_path.is_file():
        return []
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)
    origins = config.get("server", {}).get("corsAllowedOrigins", [])
    urls = []
    for origin in origins:
        if not isinstance(origin, str):
            continue
        try:
            parsed = urlsplit(origin)
            if (parsed.scheme == "https"
                    and parsed.hostname
                    and parsed.hostname.endswith(".notebooks.googleusercontent.com")
                    and parsed.username is None and parsed.password is None
                    and parsed.port in (None, 443)
                    and parsed.path in ("", "/")
                    and not parsed.query and not parsed.fragment):
                url = f"https://{parsed.hostname}/proxy/{PORT}/"
                if url not in urls:
                    urls.append(url)
        except ValueError:
            continue
    return urls


def main():
    os.chdir(ROOT)
    try:
        urls = workbench_urls()
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"Could not read local Streamlit configuration: {exc}", file=sys.stderr)
        sys.exit(1)

    print("\nReviewSense AI | TextCNN V3", flush=True)
    if urls:
        print("Open the website using your authenticated Workbench session:", flush=True)
        for url in urls:
            print(url, flush=True)
        print("Ctrl+Click the link in JupyterLab after Streamlit starts.", flush=True)
    else:
        print(f"Open on the same machine: http://127.0.0.1:{PORT}", flush=True)
        print("For Workbench, configure server.corsAllowedOrigins once in .streamlit/config.toml.", flush=True)
    print("Keep this terminal open. Press Ctrl+C to stop the server.\n", flush=True)

    # Preserve the local allowed-origin configuration and security protections.
    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", "webapp/app.py",
        "--server.address=127.0.0.1",
        f"--server.port={PORT}",
        "--server.headless=true",
        "--server.enableCORS=true",
        "--server.enableXsrfProtection=true",
        "--server.enableWebsocketCompression=false",
        "--browser.gatherUsageStats=false",
    ])


if __name__ == "__main__":
    main()
