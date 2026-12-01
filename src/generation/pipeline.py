"""
src/generation/pipeline.py

End-to-end pipeline: user query → classify → retrieve → enrich → generate → return result.

Features:
  - CHITCHAT:  Quick conversational greeting, no vector retrieval.
  - CONSULT:   Grounded conversational coworker advice with inline [DOC-ID] tags.
  - BROWSE / CLARIFY: Scoping guidance and library discovery.
  - GENERATE:  Full grounded pitch card, slide deck, or cold email artifact.
  - SYNTHESIS: Cross-source creative brainstorm — wider retrieval (top_k=30, top_n=10),
               proposes NEW use cases by combining source building blocks, fully citable.
  - Multi-turn conversation history support for contextual follow-ups.
  - _enrich_company(): builds company context from user-provided hints + optional Gemini [web] enrichment.
  - _assess_source_quality(): detects template-only vs. case-study sources.
"""

import os
import json
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from src.utils.db import get_db_connection

from src.utils.gemini_client import get_gemini_client
from src.retrieval.retriever import retrieve, retrieve_topic_cluster
from src.retrieval.capability_retriever import capability_retrieve
from src.generation.classifier import classify_intent_full, extract_company_name, ClientInfo
from src.generation.prompt_builder import build_prompt
from src.generation.generator import generate, GenerationResult
from src.generation.evidence_analyzer import analyze_evidence
from src.generation.capability_mapper import build_capability_map
from src.generation.innovation_engine import generate_innovation_candidates, RequestContext
from src.generation.novelty_checker import check_candidates_novelty
from src.generation.grounding_validator import validate_candidates_grounding
from src.generation.candidate_selector import select_candidates
from src.generation.retrieval_router import (
    RetrievalVerdict,
    route_retrieval_verdict,
    infer_vertical,
    extract_synthesis_target_domain,
    detect_non_library_target,
    extract_requested_vertical,
)
from src.retrieval.email_template_retriever import retrieve_email_template

PROJECT_ROOT = Path(__file__).parent.parent.parent

# Env flag: set ENRICH_COMPANY_WITH_AI=false to skip the Gemini enrichment call
_AI_ENRICH_ENABLED = os.environ.get("ENRICH_COMPANY_WITH_AI", "true").lower() != "false"


# ── Company intel (legacy SQLite crawl) ───────────────────────────────────────

def _get_company_intel(company_name: str | None) -> dict | None:
    """Pull best matching crawled page intel for a company name from Cloud SQL."""
    if not company_name:
        return None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT extracted FROM crawled_pages WHERE status='ok' "
            "ORDER BY id LIMIT 1;"
        )
        row = cur.fetchone()
        conn.close()
        # extracted is JSONB — already a dict, no json.loads() needed
        if row and row['extracted']:
            return {"extracted": row['extracted']}
    except Exception:
        pass
    return None


# ── Company context enrichment ────────────────────────────────────────────────

def _enrich_company(client_info: ClientInfo) -> dict:
    """
    Build a company context dict from:
      1. User-provided description → tagged [user-provided]
      2. Optional Gemini-powered public facts → tagged [web]

    Returns:
      {
        "client_name": str | None,
        "company_name": str | None,
        "enrichment_lines": [{"text": ..., "source": "[user-provided]"|"[web]"}],
        "source_quality": "user-provided" | "enriched"
      }
    """
    enrichment_lines = []
    source_quality   = "user-provided"

    # 1. Seed from user-provided description
    if client_info.company_description:
        enrichment_lines.append({
            "text":   client_info.company_description,
            "source": "[user-provided]",
        })

    # 2. Optional Gemini enrichment for well-known brands
    company_name = client_info.company_name or ""
    _looks_like_brand = (
        len(company_name) > 2
        and not any(g in company_name.lower() for g in ["a company", "our client", "the prospect", "econz"])
    )

    if _AI_ENRICH_ENABLED and _looks_like_brand and company_name:
        try:
            client = get_gemini_client()
            enrich_prompt = (
                f"Provide exactly 2-3 brief, factual, publicly known statements about the company '{company_name}'. "
                "Focus on: industry/vertical, approximate scale or market position, and anything relevant to B2B sales. "
                "Output ONLY a JSON array of strings, e.g. [\"Operates in 200+ countries.\", \"Processes billions in transactions annually.\"]. "
                "If the company is not well-known or you are uncertain, return an empty array []."
            )
            resp = client.models.generate_content(
                model=os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
                contents=enrich_prompt,
            )
            raw = resp.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            facts = json.loads(raw)
            if isinstance(facts, list):
                for fact in facts[:3]:
                    if isinstance(fact, str) and fact.strip():
                        enrichment_lines.append({
                            "text":   fact.strip(),
                            "source": "[web]",
                        })
                source_quality = "enriched"
        except Exception as e:
            print(f"[pipeline] Company enrichment skipped: {e}")

    return {
        "client_name":      client_info.client_name,
        "company_name":     client_info.company_name,
        "enrichment_lines": enrichment_lines,
        "source_quality":   source_quality,
    }


# ── Source quality assessment ─────────────────────────────────────────────────

def _assess_source_quality(related_files: list[dict]) -> tuple[str, list[dict]]:
    """
    Classify the quality of matched sources and reorder so case studies
    are preferred for grounding when mixed with templates.

    Returns:
      (source_quality_note, reordered_related_files)
      source_quality_note: "case_study" | "mixed" | "template_only"
    """
    if not related_files:
        return "case_study", related_files

    template_types = {"email_template", "persona_template", "template"}

    all_template  = all(f.get("doc_type", "") in template_types for f in related_files)
    any_template  = any(f.get("doc_type", "") in template_types for f in related_files)
    any_case_study = any(f.get("doc_type", "") not in template_types for f in related_files)

    if all_template:
        return "template_only", related_files

    if any_template and any_case_study:
        case_studies = [f for f in related_files if f.get("doc_type", "") not in template_types]
        templates    = [f for f in related_files if f.get("doc_type", "") in template_types]
        return "mixed", case_studies + templates

    return "case_study", related_files


# ── Contextual query resolver ─────────────────────────────────────────────────

def _resolve_retrieval_query(user_query: str, history: list[dict] | None) -> str:
    """
    If the query has referential pronouns ('that', 'this', 'same', 'them') or followup keywords,
    enrich the retrieval query with context from previous user turns.
    """
    if not history:
        return user_query

    q_lower = user_query.lower()
    referential_keywords = ["that", "this", "it", "them", "same", "above", "earlier", "previous", "email", "pitch", "deck", "topic"]
    if any(re.search(rf"\b{kw}\b", q_lower) for kw in referential_keywords):
        # Look back up to 2 prior user messages
        prior_user_queries = []
        for m in history:
            if isinstance(m, dict):
                if m.get("role") == "user" and m.get("content"):
                    prior_user_queries.append(str(m.get("content")))
                elif m.get("user"):
                    prior_user_queries.append(str(m.get("user")))
        if prior_user_queries:
            last_q = prior_user_queries[-1]
            return f"{last_q} {user_query}"

    return user_query

def extract_requested_vertical(user_query: str, chunks: list[dict] | None = None) -> str:
    """
    Extract the requested target vertical/industry from the user query.
    Takes precedence over the majority tag of retrieved chunks so cross-domain
    synthesis (e.g. Fintech -> Healthcare) targets the requested domain.
    """
    q_lower = user_query.lower()
    if any(k in q_lower for k in ["airport", "airports", "aviation", "airline", "airlines", "terminal", "flight", "runway", "gate", "baggage", "ground handling"]):
        return "airport"
    if any(k in q_lower for k in ["health", "healthcare", "hospital", "hospitals", "icu", "patient", "clinical", "medical", "physician", "doctor"]):
        return "healthcare"
    if any(k in q_lower for k in ["retail", "ecommerce", "e-commerce", "store", "merchandising"]):
        return "retail"
    if any(k in q_lower for k in ["logistics", "supply chain", "warehouse", "transport", "shipping", "freight", "seaport"]):
        return "logistics"
    if any(k in q_lower for k in ["manufacturing", "factory", "industrial", "assembly", "plant"]):
        return "manufacturing"
    if any(k in q_lower for k in ["energy", "utilities", "utility", "oil", "gas", "power grid"]):
        return "energy"
    if any(k in q_lower for k in ["construction", "site management", "mining"]):
        return "construction"
    if any(k in q_lower for k in ["education", "edtech", "university", "school"]):
        return "education"
    if any(k in q_lower for k in ["government", "public sector", "agency", "civic"]):
        return "government"
    if any(k in q_lower for k in ["telecom", "telecommunications"]):
        return "telecom"
    if any(k in q_lower for k in ["automotive", "vehicle", "mobility"]):
        return "automotive"
    # Fallback to source document vertical or general
    return infer_vertical(user_query, chunks or []) or "general"


def _compute_evidence_status(
    intent_type: str,
    retrieved_chunks: list[dict],
    grounding_validations: list,
    innovation_candidates: list,
    retrieval_verdict: "RetrievalVerdict | None",
) -> str:
    """
    Derive the evidence status label from actual pipeline state.

    Returns one of:
      "EVIDENCE_BACKED"       — chunks retrieved, grounding validated, verified
      "GROUNDED_ADVISORY"     — CONSULT advisory with grounded retrieved chunks
      "PARTIALLY_GROUNDED"    — some chunks retrieved but not all capabilities verified
      "PROPOSED"              — cross-domain application, no domain-specific evidence
      "INSUFFICIENT_EVIDENCE" — no relevant chunks retrieved at all
    """
    if not retrieved_chunks:
        return "INSUFFICIENT_EVIDENCE"

    if intent_type == "SYNTHESIS":
        if not grounding_validations and not innovation_candidates:
            return "PROPOSED"
        safe_count = sum(
            1 for g in grounding_validations
            if getattr(g, "is_safe_to_generate", False)
        )
        total = len(grounding_validations) if grounding_validations else 1
        ratio = safe_count / total
        if ratio >= 0.8:
            return "PARTIALLY_GROUNDED"   # best achievable for cross-domain — no domain doc exists
        return "PROPOSED"

    if intent_type == "GENERATE":
        if retrieval_verdict and retrieval_verdict.verdict == "MATCH":
            return "EVIDENCE_BACKED"
        if retrieval_verdict and retrieval_verdict.verdict == "TOPIC_COVERED":
            return "PARTIALLY_GROUNDED"
        return "PROPOSED"

    # CONSULT: advisory responses (Per User Approval: "Grounded Advisory")
    if len(retrieved_chunks) >= 1:
        return "GROUNDED_ADVISORY"
    return "INSUFFICIENT_EVIDENCE"


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    user_query: str,
    filters: dict | None = None,
    top_k: int = 20,
    top_n: int = 5,
    use_reranker: bool = True,
    history: list[dict] | None = None,
) -> GenerationResult:
    """
    Full RAG pipeline:
      1. Classify intent (CHITCHAT, BROWSE, CLARIFY, CONSULT, GENERATE)
      2. If CHITCHAT: return direct greeting immediately.
      3. Retrieve relevant chunks (contextualized with history if referential).
      4. Format & assess source quality.
      5. Enrich company context.
      6. Build prompt (coworker consultative vs. structured deliverable).
      7. Generate output.
    """
    # Step 1: Classify
    intent       = classify_intent_full(user_query)
    output_type  = intent.output_type
    company_name = extract_company_name(user_query)

    print(
        f"[pipeline] Intent: {intent.intent_type} (output_type={output_type}) | "
        f"include_email={intent.include_email} | "
        f"include_deck={intent.include_deck} | "
        f"client_info={'yes' if intent.client_info else 'no'} | "
        f"Target company: {company_name or 'not detected'}"
    )

    # ── Immediate CHITCHAT route ──────────────────────────────────────────────
    if intent.intent_type == "CHITCHAT":
        q_lower = user_query.lower()
        if "thank" in q_lower or "thx" in q_lower:
            reply = "You're very welcome! Let me know if you need anything else — whether it's looking up a specific use case, exploring solution angles, or preparing a pitch brief."
        elif "who are you" in q_lower or "what can you do" in q_lower:
            reply = "I'm Repository AI, your solution consultant. I specialize in helping you explore and position our enterprise capabilities across all active industry verticals and solution areas. Whether you're looking for verified case studies, brainstorming new solution architectures, or preparing client-facing executive summaries and outreach, I'm here to help."
        else:
            reply = "Hello! How can I help you today? Let me know if you'd like to explore our case studies, position a solution for a specific prospect, or brainstorm new use cases across our capabilities."

        return GenerationResult(
            user_query=user_query,
            output_type="chat",
            output={"chat_response": reply},
            sources=[],
            related_files=[],
            output_flags={"include_email": False, "include_deck": False},
        )

    # ── SYNTHESIS: wider retrieval for cross-vertical coverage ────────────────
    if intent.intent_type == "SYNTHESIS":
        top_k = max(top_k, 30)   # pull from a wider pool across all verticals
        top_n = max(top_n, 10)   # keep more candidates for cross-source combination
        print(f"[pipeline] Synthesis mode: using top_k={top_k}, top_n={top_n} for wide retrieval")

    # Step 2 & 3: Run retrieval, topic-cluster pull, and company enrichment concurrently
    retrieval_query = _resolve_retrieval_query(user_query, history)

    with ThreadPoolExecutor(max_workers=3) as executor:
        if intent.intent_type == "SYNTHESIS":
            # ── SYNTHESIS: capability-aware multi-aspect retrieval ─────────────
            # Run directly (not in executor) to avoid nesting ThreadPoolExecutors
            # which could starve worker threads on capability_retrieve's internal pool.
            retrieval_result = capability_retrieve(
                query=retrieval_query,
                top_k=20,             # wider pool per aspect (was 15) — needed after per-industry balance cap
                top_n_per_aspect=5,   # more survivors per aspect before merge (was 4)
                final_top_n=top_n,
            )
            future_enrichment = None
            if intent.client_info and intent.client_info.has_data:
                future_enrichment = executor.submit(_enrich_company, intent.client_info)
            future_cluster = None
            company_context = future_enrichment.result() if future_enrichment else None
            cluster_chunks, topic_cluster_count = [], 0
        elif intent.intent_type in ("CONSULT", "GENERATE") and not filters:
            # ── CONSULT/GENERATE with no explicit filter: use capability_retrieve() ──
            # The old path used single-query cosine search (retrieve()) which always
            # biased toward Fintech because Fintech docs dominate raw cosine similarity
            # for generic queries. capability_retrieve() uses per-product-line sub-queries
            # with strict per-industry balancing, giving cross-vertical evidence.
            # Run directly (not in executor) to avoid nested ThreadPoolExecutor starvation.
            retrieval_result = capability_retrieve(
                query=retrieval_query,
                top_k=15,
                top_n_per_aspect=4,
                final_top_n=top_n,
            )
            future_enrichment = None
            if intent.client_info and intent.client_info.has_data:
                future_enrichment = executor.submit(_enrich_company, intent.client_info)

            # Topic cluster pull: use query-text vertical first (not chunk majority-tag)
            future_cluster = None
            inferred_vertical = infer_vertical(retrieval_query, [])  # query-text only, no chunk bias
            if not inferred_vertical:
                inferred_vertical = infer_vertical(retrieval_query, retrieval_result.chunks)
            if inferred_vertical:
                future_cluster = executor.submit(retrieve_topic_cluster, inferred_vertical)

            company_context = future_enrichment.result() if future_enrichment else None
            cluster_chunks, topic_cluster_count = (
                future_cluster.result() if future_cluster else ([], 0)
            )
            print(f"[pipeline] {intent.intent_type} using capability_retrieve() | vertical={inferred_vertical!r}")
        else:
            # ── Explicit filter path: single-query retrieval with filter ──────────
            future_retrieval = executor.submit(
                retrieve,
                query=retrieval_query,
                filters=filters,
                top_k=top_k,
                top_n=top_n,
                use_reranker=use_reranker,
            )
            future_enrichment = None
            if intent.client_info and intent.client_info.has_data:
                future_enrichment = executor.submit(_enrich_company, intent.client_info)

            retrieval_result = future_retrieval.result()

            # For GENERATE (and CONSULT) intents, pull the topic cluster concurrently
            # with company enrichment so we pay no extra wall-clock latency.
            future_cluster = None
            if intent.intent_type in ("GENERATE", "CONSULT"):
                inferred_vertical = infer_vertical(retrieval_query, retrieval_result.chunks)
                if inferred_vertical:
                    future_cluster = executor.submit(
                        retrieve_topic_cluster,
                        inferred_vertical,
                    )

            company_context = future_enrichment.result() if future_enrichment else None
            cluster_chunks, topic_cluster_count = (
                future_cluster.result() if future_cluster else ([], 0)
            )


    # We deliberately do not filter by absolute rerank_score (CrossEncoder logits can be negative 
    # even for relevant matches). We rely on the LLM to ignore irrelevant context if needed.

    # ── Retrieval verdict (MATCH / TOPIC_COVERED / NO_MATCH) ─────────────────
    # Only run the router for GENERATE intent — other intents keep existing behaviour.
    retrieval_verdict: RetrievalVerdict | None = None

    if intent.intent_type == "GENERATE" and retrieval_result.chunks:
        topic_cluster_doc_ids = [d.get("doc_id", "") for d in cluster_chunks if d.get("doc_id")]
        retrieval_verdict = route_retrieval_verdict(
            user_request=user_query,
            retrieved_docs=retrieval_result.chunks,
            topic_cluster_count=topic_cluster_count,
            topic_cluster_doc_ids=topic_cluster_doc_ids,
        )
        print(
            f"[pipeline] Retrieval verdict: {retrieval_verdict.verdict} "
            f"(confidence={retrieval_verdict.confidence:.2f}, "
            f"cluster_count={retrieval_verdict.topic_cluster_count}) | "
            f"{retrieval_verdict.reasoning}"
        )
    elif intent.intent_type == "GENERATE" and not retrieval_result.chunks:
        # No chunks at all — go straight to NO_MATCH unless there's cluster coverage
        if topic_cluster_count >= 3:
            retrieval_verdict = RetrievalVerdict(
                verdict="TOPIC_COVERED",
                best_doc_id=None,
                topic_cluster_doc_ids=[d.get("doc_id", "") for d in cluster_chunks],
                topic_cluster_count=topic_cluster_count,
                confidence=0.50,
                reasoning="No vector match; vertical has cluster coverage.",
            )
        else:
            retrieval_verdict = RetrievalVerdict(
                verdict="NO_MATCH",
                best_doc_id=None,
                topic_cluster_doc_ids=[],
                topic_cluster_count=0,
                confidence=0.10,
                reasoning="No vector match and insufficient vertical coverage.",
            )

    # Check for empty chunks — bail out gracefully if no verified chunks exist
    if not retrieval_result.chunks:
        if intent.intent_type == "SYNTHESIS":
            not_verified_caps = [k.replace('_', ' ') for k, v in getattr(retrieval_result, 'capability_verified', {}).items() if not v]
            caps_str = ", ".join(not_verified_caps) if not_verified_caps else "the requested capabilities"
            target_str = f" for {retrieval_result.target_domain[0]} operations" if getattr(retrieval_result, "target_domain", None) else ""
            return GenerationResult(
                user_query=user_query,
                output_type="synthesis",
                output={
                    "idea_title": f"Unverified Capabilities: {caps_str.title()}",
                    "rationale": f"Econz does not have verified case studies or deployment records in the knowledge base for {caps_str}.",
                    "new_use_case_description": (
                        f"A synthesis use case{target_str} cannot be grounded because our knowledge base contains no verified evidence "
                        f"for {caps_str}. We can explore solution architectures combining verified areas from our active enterprise library instead."
                    ),
                    "source_building_blocks": [],
                    "flagged_extrapolations": [f"Unsupported capability: {c}" for c in not_verified_caps],
                    "overall_status": "unverified_capabilities",
                    "one_slide_summary": {
                        "title": f"Unverified Capabilities: {caps_str.title()}",
                        "body": f"Problem: User requested {caps_str}{target_str}. Solution: No verified evidence found in Econz library. Why it's different: System strictly enforces capability grounding. Proof point: 0 verified building blocks.",
                        "citation": "ECONZ-VERIFICATION",
                        "verified": False,
                    }
                },
                sources=[],
                related_files=[],
                output_flags={"include_email": False, "include_deck": False},
            )

        if intent.intent_type == "CONSULT":
            # Try a broad single-query fallback before giving up — generic queries like
            # "what are the econz capabilities" may have zero capability-aspect hits but
            # will find relevant overview docs via straight semantic search.
            try:
                from src.retrieval.retriever import retrieve as _broad_retrieve
                _broad_result = _broad_retrieve(
                    query=retrieval_query,
                    filters=None,
                    top_k=20,
                    top_n=top_n,
                    use_reranker=True,
                )
                if _broad_result.chunks:
                    print(f"[pipeline] CONSULT broad-fallback recovered {len(_broad_result.chunks)} chunks for '{user_query[:60]}'")
                    retrieval_result = _broad_result
                    # Re-build related_files from the recovered chunks and continue
                    for c in retrieval_result.chunks:
                        doc_id = c.get("doc_id", "")
                        if doc_id and doc_id not in seen_docs:
                            seen_docs.add(doc_id)
                            score = c.get("rerank_score") or c.get("score", 0.0) or 0.0
                            related_files.append({
                                "doc_id":   doc_id,
                                "filename": c.get("filename", f"{doc_id}.pdf"),
                                "industry": c.get("industry", "General"),
                                "doc_type": c.get("doc_type", "use_case"),
                                "score":    round(float(score), 2),
                                "snippet":  (c.get("text") or c.get("content") or "")[:220].strip() + "...",
                            })
                    source_quality_note, related_files = _assess_source_quality(related_files)
                else:
                    from src.retrieval.capability_retriever import _discover_industries_from_qdrant
                    inds = _discover_industries_from_qdrant()
                    inds_msg = f"We currently cover: {', '.join(inds)}." if inds else "We cover multiple enterprise verticals."
                    return GenerationResult(
                        user_query=user_query,
                        output_type="chat",
                        output={
                            "chat_response": (
                                f"I don't have a grounded case study for that specific topic in our library. "
                                f"{inds_msg} "
                                f"Would you like to explore any of those verticals instead?"
                            )
                        },
                        sources=[],
                        related_files=[],
                        output_flags={"include_email": False, "include_deck": False},
                    )
            except Exception as _broad_err:
                print(f"[pipeline] CONSULT broad-fallback failed: {_broad_err}")
                from src.retrieval.capability_retriever import _discover_industries_from_qdrant
                inds = _discover_industries_from_qdrant()
                inds_msg = f"We currently cover: {', '.join(inds)}." if inds else "We cover multiple enterprise verticals."
                return GenerationResult(
                    user_query=user_query,
                    output_type="chat",
                    output={
                        "chat_response": (
                            f"I don't have a grounded case study for that specific topic in our library. "
                            f"{inds_msg} "
                            f"Would you like to explore any of those verticals instead?"
                        )
                    },
                    sources=[],
                    related_files=[],
                    output_flags={"include_email": False, "include_deck": False},
                )

    use_cases_list = []
    if intent.intent_type in ("BROWSE", "CLARIFY", "CONSULT") or intent.output_type == "chat":
        try:
            conn = get_db_connection()
            cur = conn.cursor()
            for tbl in ("ingested_documents", "documents"):
                try:
                    cur.execute(f"SELECT doc_id, filename, industry FROM {tbl}")
                    for r in cur.fetchall():
                        doc_id = r["doc_id"] if isinstance(r, dict) else r[0]
                        filename = r["filename"] if isinstance(r, dict) else r[1]
                        industry = r["industry"] if isinstance(r, dict) else r[2]
                        if doc_id and filename:
                            use_cases_list.append({"doc_id": doc_id, "filename": filename, "industry": industry or "General"})
                except Exception:
                    pass
            conn.close()
        except Exception as e:
            print(f"[pipeline] DB query for use cases list: {e}")

        # Manifest fallback if DB has no rows in current environment
        if not use_cases_list:
            try:
                import json
                from pathlib import Path
                manifest_path = Path(__file__).resolve().parent.parent.parent / "artifacts" / "ingestion" / "chunk_manifest.json"
                if manifest_path.exists():
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        mdata = json.load(f)
                        seen = set()
                        for ch in mdata.get("chunks", []):
                            doc_id = ch.get("document_id") or ch.get("doc_id")
                            if doc_id and doc_id not in seen:
                                seen.add(doc_id)
                                use_cases_list.append({
                                    "doc_id": doc_id,
                                    "filename": ch.get("source_relative_path") or f"{doc_id}.md",
                                    "industry": ch.get("industry", "General")
                                })
            except Exception:
                pass

    # Build rich related files list + assess source quality
    seen_docs     = set()
    related_files = []
    for c in retrieval_result.chunks:
        doc_id = c.get("doc_id", "")
        if doc_id and doc_id not in seen_docs:
            seen_docs.add(doc_id)
            score = c.get("rerank_score")
            if score is None:
                score = c.get("score", 0.0)
            if score is None:
                score = 0.0
            related_files.append({
                "doc_id":   doc_id,
                "filename": c.get("filename", f"{doc_id}.pdf"),
                "industry": c.get("industry", "General"),
                "doc_type": c.get("doc_type", "use_case"),
                "score":    round(float(score), 2),
                "snippet":  (c.get("text") or c.get("content") or "")[:220].strip() + "...",
            })

    source_quality_note, related_files = _assess_source_quality(related_files)

    print(
        f"[pipeline] Retrieved {len(retrieval_result.chunks)} chunks across "
        f"{len(related_files)} files | source_quality={source_quality_note}"
    )

    if company_context:
        print(f"[pipeline] Enriched company context: {company_context.get('company_name')} "
              f"({len(company_context.get('enrichment_lines', []))} lines)")

    # Step 5: Legacy SQLite company intel (fallback when no structured client_info)
    company_intel = None
    if not company_context:
        company_intel = _get_company_intel(company_name)

    # Steps 5b-5g: Evidence extraction, capability mapping, and (for SYNTHESIS)
    # innovation candidate generation, novelty checking, grounding validation, and selection.
    # Each stage is isolated in its own try/except so a failure in one stage does NOT
    # silently abort the entire chain (the old monolithic try/except did this).
    structured_evidence = []
    capability_map_data = None
    innovation_candidates_data = []
    novelty_results_data = []
    grounding_validations_data = []
    candidate_selection_data = None
    # Stage-scoped objects kept in outer scope for downstream reuse
    _evidence_objects = []
    _cap_map = None
    _cand_objs = []
    _grounding_validations = []

    if retrieval_result and retrieval_result.chunks:
        # ── Stage 5b: Structured evidence extraction ─────────────────────────
        try:
            _evidence_objects = analyze_evidence(retrieval_result, user_query=user_query)
            structured_evidence = [ev.model_dump() for ev in _evidence_objects]
            print(f"[pipeline] Extracted structured evidence across {len(structured_evidence)} sources")
        except Exception as e:
            import traceback
            print(f"[pipeline] Stage 5b (evidence extraction) error: {e}")
            traceback.print_exc()

        # ── Stage 5c: Capability map ──────────────────────────────────────────
        if _evidence_objects:
            try:
                _cap_map = build_capability_map(_evidence_objects)
                capability_map_data = _cap_map.model_dump()
                print(f"[pipeline] Mapped {len(_cap_map.capabilities)} capabilities and {len(_cap_map.reusable_patterns)} reusable patterns")
            except Exception as e:
                print(f"[pipeline] Stage 5c (capability map) error: {e}")

        # ── Stages 5d-5g: SYNTHESIS-only pipeline ─────────────────────────────
        # Note: `getattr(intent, 'strategy', None) == 'INNOVATE'` is removed —
        # IntentResult has no 'strategy' attribute; SYNTHESIS is the only synthesis trigger.
        if intent.intent_type == "SYNTHESIS" and _cap_map and _evidence_objects:

            # Stage 5d: Generate innovation candidates
            try:
                _detected_target = (
                    retrieval_result.target_domain[0]
                    if hasattr(retrieval_result, "target_domain") and retrieval_result.target_domain
                    else None
                )
                _target_ind = (
                    _detected_target
                    or extract_synthesis_target_domain(user_query)
                    or extract_requested_vertical(user_query)
                )
                _req_ctx = RequestContext(
                    user_query=user_query,
                    target_industry=_target_ind,
                    company_name=company_name,
                    company_description=intent.client_info.company_description if intent.client_info else None,
                )
                cand_list = generate_innovation_candidates(
                    request_context=_req_ctx,
                    capability_map=_cap_map,
                    evidence_list=_evidence_objects,
                )
                _cand_objs = cand_list.candidates
                innovation_candidates_data = [c.model_dump() for c in _cand_objs]
                print(f"[pipeline] Generated {len(innovation_candidates_data)} innovation candidates")
            except Exception as e:
                import traceback
                print(f"[pipeline] Stage 5d (innovation candidates) error: {e}")
                traceback.print_exc()

            # Stage 5e: Novelty check
            if _cand_objs:
                try:
                    batch_novelty = check_candidates_novelty(
                        candidates=_cand_objs,
                        evidence_list=_evidence_objects,
                        capability_map=_cap_map,
                    )
                    novelty_results_data = [n.model_dump() for n in batch_novelty.evaluations]
                    print(f"[pipeline] Novelty checked: {batch_novelty.retained_count}/{batch_novelty.evaluated_count} retained")
                except Exception as e:
                    print(f"[pipeline] Stage 5e (novelty check) error: {e}")

            # Stage 5f: Grounding validation
            _grounding_validations = []
            if _cand_objs:
                try:
                    batch_grounding = validate_candidates_grounding(
                        candidates=_cand_objs,
                        evidence_list=_evidence_objects,
                        capability_map=_cap_map,
                    )
                    _grounding_validations = batch_grounding.validations
                    grounding_validations_data = [g.model_dump() for g in _grounding_validations]
                    print(f"[pipeline] Grounding validated: {batch_grounding.safe_count}/{batch_grounding.validated_count} safe to generate")
                except Exception as e:
                    print(f"[pipeline] Stage 5f (grounding validation) error: {e}")

            # Stage 5g: Candidate selection
            if _cand_objs and _grounding_validations:
                try:
                    from src.generation.novelty_checker import NoveltyResult as _NoveltyResult
                    _nov_objs = [_NoveltyResult(**n) for n in novelty_results_data] if novelty_results_data else []
                    selection_res = select_candidates(
                        candidates=_cand_objs,
                        novelty_results=_nov_objs,
                        grounding_results=_grounding_validations,
                        request_context=_req_ctx,
                    )
                    candidate_selection_data = selection_res.model_dump()
                    prim_title = selection_res.primary_candidate.candidate.idea_title if selection_res.primary_candidate else "None"
                    print(f"[pipeline] Candidate selection: {selection_res.total_selected} selected (Primary: {prim_title})")
                except Exception as e:
                    import traceback
                    print(f"[pipeline] Stage 5g (candidate selection) error: {e}")
                    traceback.print_exc()

    # Step 5h: Retrieve industry email template reference if email is requested
    email_template = None
    if intent.include_email or output_type == "email":
        target_vertical = (
            (retrieval_verdict.requested_vertical if retrieval_verdict and retrieval_verdict.requested_vertical else None)
            or extract_requested_vertical(user_query)
            or (infer_vertical(retrieval_query, retrieval_result.chunks) if 'retrieval_result' in locals() and retrieval_result and retrieval_result.chunks else None)
        )
        if not target_vertical and history:
            for turn in reversed(history):
                hist_text = turn.get("user", "") + " " + str(turn.get("assistant", ""))
                target_vertical = extract_requested_vertical(hist_text)
                if target_vertical:
                    break

        template_variant = getattr(intent, "email_template_variant", "TEMPLATE_A")
        try:
            email_template = retrieve_email_template(
                industry=target_vertical,
                template_variant=template_variant,
            )
            if email_template:
                print(f"[pipeline] Retrieved email template: {email_template.get('template_name')} (Tier {email_template.get('tier')}) for vertical '{target_vertical}'")
        except Exception as e:
            print(f"[pipeline] Failed to retrieve email template: {e}")

    # ── GENERATE: branch by retrieval verdict ────────────────────────────────
    if intent.intent_type == "GENERATE" and retrieval_verdict is not None:
        verdict_str       = retrieval_verdict.verdict
        verdict_cluster_n = retrieval_verdict.topic_cluster_count

        if verdict_str in ("TOPIC_COVERED", "NO_MATCH"):
            fallback_output_type = (
                "topic_informed" if verdict_str == "TOPIC_COVERED" else "out_of_domain"
            )

            fb_system_prompt, fb_user_prompt = build_prompt(
                user_request=user_query,
                retrieval_result=retrieval_result,
                output_type=fallback_output_type,
                company_name=company_name,
                company_intel=company_intel,
                include_email=intent.include_email,
                client_info=intent.client_info,
                enrichment=company_context,
                source_quality_note=source_quality_note,
                intent_type=verdict_str,
                history=history,
                topic_cluster=cluster_chunks if verdict_str == "TOPIC_COVERED" else None,
                related_snippets=retrieval_result.chunks[:3] if verdict_str == "NO_MATCH" else None,
                requested_vertical=retrieval_verdict.requested_vertical,
                email_template=email_template,
            )

            fb_source_ids = list(set(
                d.get("doc_id", "") for d in
                (cluster_chunks if cluster_chunks else retrieval_result.chunks)
                if d.get("doc_id")
            ))
            fb_output_flags = {"include_email": intent.include_email, "include_deck": intent.include_deck}

            fb_result = generate(
                user_query=user_query,
                system_prompt=fb_system_prompt,
                user_prompt=fb_user_prompt,
                output_type=fallback_output_type,
                source_doc_ids=fb_source_ids,
                related_files=related_files,
                output_flags=fb_output_flags,
                company_context=company_context,
                source_quality_note=source_quality_note,
                retrieval_verdict=verdict_str,
                topic_cluster_count=verdict_cluster_n,
                structured_evidence=structured_evidence,
                capability_map=capability_map_data,
                innovation_candidates=innovation_candidates_data,
                novelty_results=novelty_results_data,
                grounding_validations=grounding_validations_data,
                candidate_selection=candidate_selection_data,
            )

            if fb_result.error:
                print(f"[pipeline] Fallback generation error ({verdict_str}): {fb_result.error}")
            else:
                print(f"[pipeline] Fallback generated: verdict={verdict_str}, cluster_n={verdict_cluster_n}")

            return fb_result
        # verdict == "MATCH": fall through to grounded pipeline below

    # Step 6: Build prompt (grounded / MATCH path)
    system_prompt, user_prompt = build_prompt(
        user_request=user_query,
        retrieval_result=retrieval_result,
        output_type=output_type,
        company_name=company_name,
        company_intel=company_intel,
        include_email=intent.include_email,
        client_info=intent.client_info,
        enrichment=company_context,
        source_quality_note=source_quality_note,
        intent_type=intent.intent_type,
        use_cases_list=use_cases_list,
        history=history,
        candidate_selection=candidate_selection_data,
        email_template=email_template,
    )

    # Step 7: Generate
    source_doc_ids = [c["doc_id"] for c in retrieval_result.chunks]
    output_flags   = {"include_email": intent.include_email, "include_deck": intent.include_deck}

    # Show sources from current turn so the evidence panel and user have full visibility into retrieved context
    related_files_for_ui = related_files
    sources_for_ui = list(set(source_doc_ids))

    _evidence_status = _compute_evidence_status(
        intent_type=intent.intent_type,
        retrieved_chunks=retrieval_result.chunks if retrieval_result else [],
        grounding_validations=_grounding_validations,
        innovation_candidates=_cand_objs,
        retrieval_verdict=retrieval_verdict,
    )

    result = generate(
        user_query=user_query,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_type=output_type,
        source_doc_ids=sources_for_ui,
        related_files=related_files_for_ui,
        output_flags=output_flags,
        company_context=company_context,
        source_quality_note=source_quality_note,
        retrieval_verdict=_evidence_status,
        topic_cluster_count=retrieval_verdict.topic_cluster_count if retrieval_verdict else 0,
        structured_evidence=structured_evidence,
        capability_map=capability_map_data,
        innovation_candidates=innovation_candidates_data,
        novelty_results=novelty_results_data,
        grounding_validations=grounding_validations_data,
        candidate_selection=candidate_selection_data,
    )

    if result.error:
        print(f"[pipeline] Generation error: {result.error}")
    else:
        status  = result.output.get("overall_status", "unknown")
        flagged = len(result.output.get("flagged_claims", []))
        print(f"[pipeline] Generated: status={status}, flagged_claims={flagged}")

    return result
