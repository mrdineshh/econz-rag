"""
scripts/check_output.py

Phase 4 verification script.
Renders a mock GenerationResult into:
  1. A .pptx slide deck
  2. A .eml email file
  3. An HTML email preview

Verifies:
  - Files exist and are non-zero size
  - PPTX has correct slide count (4)
  - .eml has correct MIME headers
  - HTML preview contains amber [unverified] highlight for flagged state

Usage:
    python scripts/check_output.py
"""

import sys
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.output.renderer import render

# ── Mock GenerationResult.output dicts ───────────────────────
MOCK_VERIFIED = {
    "matched_source_label": "Matched case-study-04 · route optimization, logistics vertical",
    "one_slide_summary": {
        "title": "Route optimization for mid-market 3PLs",
        "body": "Cut fuel costs 18% for a comparable logistics client within one quarter.",
        "citation": "case-study-04",
        "verified": True,
    },
    "email_draft": {
        "subject": "Cutting fuel costs at Northbridge",
        "body": "We helped a similar 3PL reduce fuel spend 18% in one quarter [case-study-04] — worth a 15-minute call?",
        "citation": "case-study-04",
        "verified": True,
    },
    "overall_status": "verified",
    "flagged_claims": [],
}

MOCK_FLAGGED = {
    "matched_source_label": "Matched case-study-04 · route optimization, logistics vertical",
    "one_slide_summary": {
        "title": "Route optimization for mid-market 3PLs",
        "body": "Cut fuel costs 18% for a comparable logistics client within one quarter.",
        "citation": "case-study-04",
        "verified": True,
    },
    "email_draft": {
        "subject": "Cutting fuel costs at Northbridge Logistics",
        "body": "We helped a similar 3PL reduce fuel spend 18% in one quarter [case-study-04] "
                "— and cut driver turnover by 30% in the same rollout [unverified] — worth a 15-minute call?",
        "citation": "case-study-04",
        "verified": False,
    },
    "overall_status": "flagged",
    "flagged_claims": [
        {"text": '"cut driver turnover by 30%"', "reason": "no matching source found"},
    ],
}


def check(label: str, condition: bool, detail: str = ""):
    status = "[PASS]" if condition else "[FAIL]"
    msg = f"  {status} {label}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    return condition


def main():
    print("\n" + "=" * 60)
    print("  Phase 4 — Output Rendering Verification")
    print("=" * 60)

    results = []

    # ── Test 1: Verified state → PPTX + EML ──────────────────
    print("\n  TEST 1: Verified state — render both formats")
    result1 = render(MOCK_VERIFIED, format="both")

    r = check("No render error", not result1.error, result1.error)
    results.append(r)

    if result1.pptx_path:
        size = result1.pptx_path.stat().st_size
        r = check("PPTX file exists", result1.pptx_path.exists(), str(result1.pptx_path.name))
        results.append(r)
        r = check("PPTX is non-zero", size > 1000, f"{size:,} bytes")
        results.append(r)

        # Verify slide count via python-pptx
        try:
            from pptx import Presentation
            prs = Presentation(str(result1.pptx_path))
            r = check("PPTX has 4 slides", len(prs.slides) == 4, f"found {len(prs.slides)}")
            results.append(r)
        except Exception as e:
            results.append(False)
            print(f"  [FAIL] Could not open PPTX: {e}")

    if result1.eml_path:
        size = result1.eml_path.stat().st_size
        r = check(".eml file exists", result1.eml_path.exists(), str(result1.eml_path.name))
        results.append(r)
        r = check(".eml is non-zero", size > 200, f"{size:,} bytes")
        results.append(r)
        eml_text = result1.eml_path.read_text(encoding="utf-8")
        r = check(".eml has Subject header", "Subject:" in eml_text)
        results.append(r)
        r = check(".eml has MIME version", "MIME-Version:" in eml_text)
        results.append(r)

    # ── Test 2: Flagged state → email only, check amber highlight ──
    print("\n  TEST 2: Flagged state — email HTML has amber [unverified] highlight")
    result2 = render(MOCK_FLAGGED, format="email", to_email="prospect@northbridge.com")

    r = check("No render error", not result2.error, result2.error)
    results.append(r)

    r = check("HTML preview non-empty", len(result2.email_html) > 500)
    results.append(r)

    r = check(
        "Amber [unverified] tag in HTML",
        "background:#fef3c7" in result2.email_html,
    )
    results.append(r)

    r = check(
        "[unverified] stripped from .eml plain text",
        result2.eml_path and "[unverified]" not in result2.eml_path.read_text(encoding="utf-8").split("Content-Type: text/plain")[1].split("Content-Type: text/html")[0]
        if result2.eml_path else False,
    )
    results.append(r)

    # ── Test 3: PPTX only ────────────────────────────────────
    print("\n  TEST 3: PPTX-only render")
    result3 = render(MOCK_FLAGGED, format="pptx")
    r = check("PPTX renders from flagged result", result3.pptx_path and result3.pptx_path.exists())
    results.append(r)
    r = check("No eml_path when format=pptx", result3.eml_path is None)
    results.append(r)

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    passed = sum(results)
    total  = len(results)
    print(f"  {passed}/{total} checks passed")
    print("=" * 60)

    if all(results):
        print(f"\n[PASS] Phase 4 complete — PPTX and email output rendering verified.")
        print(f"       Files saved to: {PROJECT_ROOT / 'data' / 'outputs'}")
        sys.exit(0)
    else:
        print(f"\n[FAIL] {total - passed} check(s) failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
