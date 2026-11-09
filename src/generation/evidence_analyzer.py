"""
src/generation/evidence_analyzer.py

Module 1: Structured Evidence Extraction

Extracts an intermediate structured representation of evidence and capabilities
directly from retrieved RAG documents.

Philosophy:
- The source document is the only authority for source-grounded facts.
- Distinguishes SOURCE FACTS from MODEL INTERPRETATIONS.
- Prohibits generating new business applications or ideation at this stage.
- Ensures every capability, mechanism, problem, and proof point retains source_doc_id traceability.
"""

import json
import re
import os
from typing import Optional
from pydantic import BaseModel, Field

from src.retrieval.retriever import RetrievalResult


# ── Structured Evidence Data Models ──────────────────────────────────────────

class EconzCapability(BaseModel):
    """
    An atomic capability demonstrated and verified in a source document.
    """
    name: str = Field(description="Name or concise summary of the verified capability")
    evidence: str = Field(description="Direct snippet or quote from the source supporting this capability")
    source_doc_id: str = Field(description="The source doc_id (e.g. FIN-001)")


class SourceEvidence(BaseModel):
    """
    Structured evidence extracted from a single source document.
    Answers: 'What does this retrieved source actually establish?'
    """
    doc_id: str
    filename: Optional[str] = None
    source_vertical: Optional[str] = None
    business_problems: list[str] = Field(default_factory=list, description="Specific business problems or pain points explicitly mentioned in the source")
    econz_capabilities: list[EconzCapability] = Field(default_factory=list, description="Verified Econz capabilities demonstrated in the source")
    technical_mechanisms: list[str] = Field(default_factory=list, description="Technical mechanisms, algorithms, architectures, or integrations mentioned")
    workflows: list[str] = Field(default_factory=list, description="Operational or system workflows explicitly described")
    outcomes: list[str] = Field(default_factory=list, description="Qualitative benefits or outcomes explicitly stated")
    proof_points: list[str] = Field(default_factory=list, description="Empirical metrics, statistics, percentages, or concrete verified results")
    limitations_or_constraints: list[str] = Field(default_factory=list, description="Constraints, boundaries, or limitations noted in the document")


class StructuredEvidenceReport(BaseModel):
    """
    Container for all structured evidence extracted across multiple retrieved documents.
    """
    sources: list[SourceEvidence] = Field(default_factory=list)


# ── Evidence Extraction System Prompt ────────────────────────────────────────

_EVIDENCE_SYSTEM_PROMPT = """
You are a strict factual evidence extraction engine for Econz Wireless.
Your task is to analyze retrieved source chunks and extract an accurate, structured record of what the sources actually establish.

CRITICAL GROUNDING CONSTRAINTS:
1. The source document is the ONLY authority for source-grounded facts.
2. Do NOT infer new applications, capabilities, customers, results, ROI, or other unsupported claims.
3. Distinguish strictly between SOURCE FACTS and MODEL INTERPRETATION: only extract what is explicitly stated in the source text.
4. All solutions, technical capabilities, and systems described in these retrieved documents are demonstrated Econz capabilities.
   Populate econz_capabilities for each document with concise capability names (e.g. 'Real-Time Anomaly Detection & Scoring', 'Retrieval-Augmented Investigation', 'Document Intelligence & Ingestion Pipeline'), the direct supporting sentence as evidence, and the source_doc_id.
   Extract ALL demonstrated Econz technical capabilities, mechanisms, architectures, and workflows present in the sources.
   Do NOT suppress or filter out source capabilities just because they might differ from any downstream target industry.
5. If a category (e.g. proof_points or limitations_or_constraints) has no explicit mentions in the text, leave it as an empty list [].
6. Never invent statistics, client names, certifications, or capabilities.
7. Do not perform creative ideation or problem-solution extrapolation in this step.
"""


# ── Deterministic Heuristic Extractor ────────────────────────────────────────

def extract_evidence_heuristic(chunks: list[dict]) -> list[SourceEvidence]:
    """
    Deterministic rule-based evidence extraction from chunk metadata and text.
    Used for unit tests, offline execution, and graceful fallback if the LLM call fails.
    """
    if not chunks:
        return []

    docs_map: dict[str, dict] = {}
    for c in chunks:
        doc_id = c.get("doc_id", "")
        if not doc_id:
            continue
        if doc_id not in docs_map:
            docs_map[doc_id] = {
                "doc_id": doc_id,
                "filename": c.get("filename"),
                "industry": c.get("industry", "general"),
                "texts": [],
            }
        docs_map[doc_id]["texts"].append(c.get("text", ""))

    evidences: list[SourceEvidence] = []

    for doc_id, info in docs_map.items():
        combined_text = "\n".join(info["texts"])
        # Split on period followed by whitespace or newline, preserving decimal numbers like 99.4% or $1.2M
        sentences = [s.strip() for s in re.split(r"(?<=[a-zA-Z0-9%\)])\.\s+|\n+", combined_text) if s.strip()]

        business_problems = []
        capabilities = []
        technical_mechanisms = []
        workflows = []
        outcomes = []
        proof_points = []
        limitations = []

        # Heuristic pattern matching against document text
        for s in sentences:
            s_lower = s.lower()

            # Proof points / metrics (digits with % or specific units)
            if re.search(r"\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s*(?:ms|sec|hours?|days?|x|fold)\b|\$[\d,.]+[kmb]?", s, re.IGNORECASE):
                if any(kw in s_lower for kw in ["reduced", "improved", "saved", "achieved", "accuracy", "latency", "decreased", "increased", "efficiency", "roi", "result"]):
                    proof_points.append(s)

            # Business problems / pain points
            if any(kw in s_lower for kw in ["problem:", "challenge:", "pain point", "fraud loss", "latency issue", "compliance burden", "fatigue", "inefficient", "risk of", "vulnerability"]):
                clean_s = re.sub(r"^(?:problem|challenge|pain point)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
                if clean_s and clean_s not in business_problems:
                    business_problems.append(clean_s)

            # Capabilities & Solutions (exclude sentences explicitly labeled as problems/challenges)
            # Extended keyword list covers common technical/solution overview language.
            _CAP_KEYWORDS = [
                "solution:", "capability:", "provides", "features",
                "system enables", "allows users to", "detects", "automates",
                "scoring engine", "detection engine", "stream scoring",
                # Extended — common technical and solution overview language
                "built", "powered by", "leverages", "implements", "supports",
                "enables", "integrates", "processes", "generates", "monitors",
                "manages", "delivers", "designed to", "capable of",
                "performs", "executes", "orchestrates", "extracts", "indexes",
            ]
            if not s_lower.startswith(("problem:", "challenge:", "pain point:")):
                if any(kw in s_lower for kw in _CAP_KEYWORDS):
                    clean_s = re.sub(r"^(?:solution|capability)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
                    if clean_s:
                        cap_name = clean_s.split("—")[0].split("-")[0].strip()
                        if len(cap_name) > 60:
                            cap_name = cap_name[:60].rsplit(" ", 1)[0]
                        capabilities.append(EconzCapability(
                            name=cap_name or "Demonstrated capability",
                            evidence=clean_s,
                            source_doc_id=doc_id,
                        ))

            # Technical mechanisms
            if any(kw in s_lower for kw in ["machine learning", "ml", "real-time", "sub-100ms", "webhook", "api", "pipeline", "streaming", "llm", "rag", "vector", "qdrant", "cross-encoder", "oauth"]):
                for tech in ["Machine Learning", "Real-Time Streaming", "Sub-100ms Inference", "Webhook Integration", "RAG Pipeline", "Vector Search", "OAuth & Access Governance", "API Gateway"]:
                    if tech.lower() in s_lower and tech not in technical_mechanisms:
                        technical_mechanisms.append(tech)

            # Workflows
            if any(kw in s_lower for kw in ["workflow", "pipeline", "monitoring", "ingestion", "alerting", "reconciliation", "sync", "automation"]):
                for wf in ["Transaction Monitoring Workflow", "Automated Ingestion Pipeline", "Access Governance Sync", "Alert Prioritization"]:
                    if wf.lower() in s_lower and wf not in workflows:
                        workflows.append(wf)

            # Outcomes
            if any(kw in s_lower for kw in ["result:", "outcome:", "benefit:", "enables", "leads to", "downtime elimination"]):
                clean_s = re.sub(r"^(?:result|outcome|benefit)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
                if clean_s and clean_s not in outcomes:
                    outcomes.append(clean_s)

            # Limitations
            if any(kw in s_lower for kw in ["limitation", "constraint", "prerequisite", "requires", "not supported", "boundary"]):
                if s not in limitations:
                    limitations.append(s)

        evidences.append(SourceEvidence(
            doc_id=doc_id,
            filename=info["filename"],
            source_vertical=info["industry"],
            business_problems=business_problems[:5],
            econz_capabilities=capabilities[:5],
            technical_mechanisms=technical_mechanisms[:6],
            workflows=workflows[:4],
            outcomes=outcomes[:4],
            proof_points=proof_points[:4],
            limitations_or_constraints=limitations[:3],
        ))

    return evidences


# ── Public Evidence Analyzer ──────────────────────────────────────────────────

def analyze_evidence(
    retrieval_result: RetrievalResult,
    user_query: str | None = None,
    use_llm: bool = True,
) -> list[SourceEvidence]:
    """
    Extracts structured evidence from retrieved document chunks.
    
    Args:
        retrieval_result: RetrievalResult containing top-ranked chunks.
        user_query: Optional user query context.
        use_llm: Whether to use Gemini for structured extraction (falls back to heuristic if False/fails).
        
    Returns:
        List of SourceEvidence objects for all distinct source documents.
    """
    if not retrieval_result or not retrieval_result.chunks:
        return []

    # If LLM extraction is disabled via param or env flag, use deterministic extractor
    if not use_llm or os.environ.get("USE_LLM_EVIDENCE_ANALYZER", "true").lower() == "false":
        return extract_evidence_heuristic(retrieval_result.chunks)

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return extract_evidence_heuristic(retrieval_result.chunks)

    try:
        from google.genai import types
        from src.utils.gemini_client import get_gemini_client

        # Format input context for the extractor
        doc_blocks = []
        for c in retrieval_result.chunks[:6]:  # focus on top 6 chunks
            doc_blocks.append(
                f"--- SOURCE [{c.get('doc_id')}] (File: {c.get('filename')}, Industry: {c.get('industry')}) ---\n"
                f"{c.get('text')}\n"
            )
        formatted_context = "\n".join(doc_blocks)

        user_prompt = (
            f"Extract structured evidence from the following retrieved sources.\n"
            f"Analyze the text and extract all demonstrated Econz capabilities, business problems, mechanisms, and workflows.\n\n"
            f"{formatted_context}\n\n"
            f"Output ONLY valid JSON matching the StructuredEvidenceReport schema."
        )

        client = get_gemini_client()
        import os as _os
        response = client.models.generate_content(
            model=_os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=_EVIDENCE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=StructuredEvidenceReport,
            ),
        )

        raw_text = response.text.strip()
        parsed = json.loads(raw_text)
        report = StructuredEvidenceReport(**parsed)

        # Supplement any source that has empty econz_capabilities
        heuristic_sources = {h.doc_id: h for h in extract_evidence_heuristic(retrieval_result.chunks)}
        for src in report.sources:
            if not src.econz_capabilities:
                h_match = heuristic_sources.get(src.doc_id)
                if h_match and h_match.econz_capabilities:
                    src.econz_capabilities = h_match.econz_capabilities
                elif src.technical_mechanisms:
                    for mech in src.technical_mechanisms[:3]:
                        clean_name = mech.split("—")[0].split("-")[0].strip()
                        if len(clean_name) > 60:
                            clean_name = clean_name[:60].rsplit(" ", 1)[0]
                        src.econz_capabilities.append(EconzCapability(
                            name=clean_name or "Grounded technical capability",
                            evidence=mech,
                            source_doc_id=src.doc_id,
                        ))

        return report.sources

    except Exception as e:
        print(f"[evidence_analyzer] LLM extraction fallback to heuristic: {e}")
        return extract_evidence_heuristic(retrieval_result.chunks)
