"""
scripts/eval_need_reader.py

Runs the questions that went wrong in live chats (and a few like them) through the reading step with REAL Vertex AI
models, and says which behaviour was right. Costs a few thousand tokens per model. Reads no company data.

    .venv\\Scripts\\python.exe scripts\\eval_need_reader.py                      uses your gcloud sign-in
    .venv\\Scripts\\python.exe scripts\\eval_need_reader.py --models a b
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google import genai                                    # noqa: E402
from google.oauth2.credentials import Credentials           # noqa: E402

from src.conversation import need_reader                    # noqa: E402

INDUSTRIES = ["AI & GenAI", "BFSI", "Cloud", "Crm", "Digital Native", "Fintech", "Gemini Enterprise", "Google Workspace",
              "Healthcare", "Human Resource Management Hrm", "IT/ITES", "Manufacturing", "NBFC",
              "Pharmaceuticals & Life Sciences", "Retail & E-commerce"]

# (question, industry that may filter, what may be written, a word one search should contain or "")
CASES = [
    ("i have a client who works in some large scale business and wants to store all his customer and deal information properly, "
     "do we have anything on that", "", [], "crm"),
    ("is there any tool regarding CRM", "", [], "crm"),
    ("i need a solution to manage my finances and contracts", "", [], ""),
    ("im interested in something where it will manage my contracts and where i can send those outto my clients", "", [], ""),
    ("I ahve a client who is looking for a centralised platform where he will be able to manage deals, contracts, and can able "
     "to send mails and invites form it. help me with this", "", [], "crm"),
    ("something to manage contacts and keep notes about each lead", "", [], "crm"),
    ("do we have an app that can send mails", "", [], ""),
    ("my team wants to meet clients and drive sales, anything for that?", "", [], ""),
    ("show only healthcare use cases", "Healthcare", [], ""),
    ("what do we have for a hospital to handle patient queries", "Healthcare", [], ""),
    ("draft an email to my client about our CRM solution", "", ["EMAIL"], "crm"),
    ("make a presentation on fraud detection for a bank", "BFSI", ["PRESENTATION"], ""),
]


def _token() -> str:
    gcloud = shutil.which("gcloud.cmd") or shutil.which("gcloud") or str(
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd")
    return subprocess.run([gcloud, "auth", "print-access-token"], capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])
    ap.add_argument("--project", default="testing-vaishnavi")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    client = genai.Client(vertexai=True, project=args.project, location="global", credentials=Credentials(_token()))

    for model in args.models:
        passed, failures, tokens_in, tokens_out, seconds = 0, [], 0, 0, 0.0

        def generate(name: str, prompt: str) -> str:
            nonlocal tokens_in, tokens_out
            response = client.models.generate_content(
                model=name, contents=prompt,
                config={"system_instruction": need_reader._PROMPT, "response_mime_type": "application/json", "temperature": 0})
            usage = response.usage_metadata
            tokens_in += usage.prompt_token_count or 0
            tokens_out += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
            return response.text or ""

        for question, industry, write, term in CASES * args.repeat:
            started = time.perf_counter()
            found = need_reader.read_need(question, industries=INDUSTRIES, generate=generate, model=model)
            seconds += time.perf_counter() - started
            problems = []
            if found is None:
                problems.append("nothing read")
            else:
                if found.industry_only != industry:
                    problems.append(f"industry={found.industry_only!r}, expected {industry!r}")
                if found.write_request != write:
                    problems.append(f"write={found.write_request}, expected {write}")
                if term and not any(term in q.lower() for q in found.queries()):
                    problems.append(f"no search mentions {term!r}: {found.queries()}")
            if problems:
                failures.append(f"  FAIL {question[:70]}... : {'; '.join(problems)}")
            else:
                passed += 1
        total = len(CASES) * args.repeat
        print(f"{model}: {passed}/{total} correct | average {seconds / total:.1f}s | "
              f"average tokens in {tokens_in // total}, out {tokens_out // total}")
        print("\n".join(failures))
    return 0


if __name__ == "__main__":
    sys.exit(main())
