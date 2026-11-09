"""
scripts/start_server.py

CLI command to launch the Econz RAG FastAPI backend server.

Usage:
    python scripts/start_server.py
    python scripts/start_server.py --port 8000 --host 0.0.0.0
"""

import sys
import argparse
from pathlib import Path

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Start the Econz RAG API server")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--no-reload", dest="reload", action="store_false", default=True, help="Disable auto-reload")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Starting Econz RAG API Server")
    print(f"  URL : http://{args.host}:{args.port}")
    print(f"  Docs: http://{args.host}:{args.port}/docs")
    print("=" * 60 + "\n")

    uvicorn.run(
        "api.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
