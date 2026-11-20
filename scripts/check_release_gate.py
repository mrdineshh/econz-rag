"""
scripts/check_release_gate.py

Exit code 0 only if a COMPLETE release-gate run passed on exactly the code that is about to be released (see
src/evaluation/release_gate.release_allowed). scripts/deploy_cloud_run.ps1 calls it before building anything.

    python scripts/check_release_gate.py [--max-age-hours 24]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-age-hours", type=float, default=24.0)
    args = ap.parse_args()
    from src.evaluation.release_gate import release_allowed
    from src.evaluation.run_metadata import code_fingerprint

    decision = release_allowed(ROOT / "eval" / "runs", code_fingerprint(), args.max_age_hours)
    print(("RELEASE GATE OK: " if decision["allowed"] else "RELEASE GATE NOT SATISFIED: ") + decision["reason"])
    return 0 if decision["allowed"] else 1


if __name__ == "__main__":
    sys.exit(main())
