"""
check_imports.py — Phase 0
Confirms all four required packages import cleanly in the venv.
Run: python check_imports.py
"""

import sys

results = []

packages = [
    ("langgraph",              "langgraph"),
    ("langchain-google-genai", "langchain_google_genai"),
    ("qdrant-client",         "qdrant_client"),
    ("psycopg2-binary",       "psycopg2"),
]

print("=" * 50)
print("Phase 0 — Import Check")
print("=" * 50)

all_pass = True
for pkg_name, import_name in packages:
    try:
        mod = __import__(import_name)
        version = getattr(mod, "__version__", "version unknown")
        print(f"  [OK] {pkg_name:30s} ({version})")
    except ImportError as e:
        print(f"  [FAIL] {pkg_name:28s} — {e}")
        all_pass = False

print("=" * 50)
if all_pass:
    print("[PASS] All four packages imported cleanly.")
    sys.exit(0)
else:
    print("[FAIL] One or more imports failed — check your venv and requirements.txt.")
    sys.exit(1)
