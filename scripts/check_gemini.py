"""
scripts/check_gemini.py — Phase 0

Proves the Gemini API is reachable and returns schema-constrained JSON
using the official Google GenAI SDK (google.genai).
"""

import json
import os
import sys
from pathlib import Path
from pydantic import BaseModel

# Load from .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    print("[FAIL] GEMINI_API_KEY environment variable is not set.")
    print("       Set it in your terminal or in the .env file:")
    print("       $env:GEMINI_API_KEY='your-key-here'    (PowerShell)")
    sys.exit(1)

try:
    from google import genai
    from google.genai import types
except ImportError:
    print("[FAIL] google-genai is not installed.")
    print("       Run: pip install google-genai")
    sys.exit(1)

MODEL = "gemini-2.5-flash"

class TestOutput(BaseModel):
    name: str
    confidence: float

PROMPT = (
    "You are a test helper. "
    "Return a JSON object with a 'name' field containing any company name "
    "and a 'confidence' field containing a number between 0 and 1."
)

print("=" * 60)
print("Phase 0 — Gemini API Structured Output Check")
print(f"  Model : {MODEL}")
print(f"  Schema: {TestOutput.model_json_schema()}")
print("=" * 60)

try:
    client = genai.Client(api_key=API_KEY)
    response = client.models.generate_content(
        model=MODEL,
        contents=PROMPT,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TestOutput,
        ),
    )
    raw_text = response.text.strip()
    print(f"\nRaw response text:\n  {raw_text}\n")

    parsed = json.loads(raw_text)
    assert isinstance(parsed.get("name"), str), f"'name' should be a string, got: {type(parsed.get('name'))}"
    assert isinstance(parsed.get("confidence"), (int, float)), f"'confidence' should be a number, got: {type(parsed.get('confidence'))}"

    print(f"  name       = {parsed['name']!r}")
    print(f"  confidence = {parsed['confidence']}")
    print("\n[PASS] Gemini returned valid schema-constrained JSON.")
    sys.exit(0)

except Exception as e:
    print(f"[FAIL] API call raised an exception: {type(e).__name__}: {e}")
    sys.exit(1)
