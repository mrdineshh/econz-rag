"""
src/generation/classifier.py

Detects user intent and deliverable requirements from natural language requests.

Routes requests into 6 intent categories:
  - CHITCHAT:   Greetings, small talk, gratitude (no info need, no retrieval)
  - BROWSE:     Exploring library verticals and use case coverage broadly (no specific target)
  - CLARIFY:    Query is too vague to determine the task (insufficient information)
  - CONSULT:    Ask/explain/advice about Econz or a capability; no request to generate a
                use case/application (retrieval-backed conversational response)
  - GENERATE:   Wants one or more EXISTING/RELEVANT use cases for a domain/problem
                (also handles pitch cards, emails, decks where context is sufficient)
  - SYNTHESIS:  Wants to COMBINE / ADAPT / APPLY capabilities to create a NEW application,
                especially in another domain — detected via ACTION VERBS, not domain lists

Architecture:
  1. High-confidence deterministic rules (phases 1-5) — zero latency
  2. Semantic intent classifier via Gemini (phase 6) — only for genuinely ambiguous cases
  3. The target domain is extracted INDEPENDENTLY of the intent classification.

Key semantic boundary:
  "What use cases do we have for fintech?"         → GENERATE  (existing library lookup)
  "How could Econz capabilities help fintech?"     → SYNTHESIS (new application exploration)
  "What new applications could Econz support in fintech?" → SYNTHESIS
  "What AI capabilities does Econz have for hospitals?"   → CONSULT  (explanation query)
"""

import re
import json
import os
import time
from dataclasses import dataclass, field


OUTPUT_TYPES = ("pitch", "email", "summary", "chat", "synthesis")

# ── Client / Company context parsed from the user query ───────────────────────

@dataclass
class ClientInfo:
    """
    Structured prospect info parsed from the user's query.
    Populated when the user includes hints like:
      client: Vaibhav / company: PayPal — a digital wallet platform
    """
    client_name: str | None          # from "client: X"
    company_name: str | None         # from "company: Y"
    company_description: str | None  # from "— description after company name"

    @property
    def has_data(self) -> bool:
        return bool(self.client_name or self.company_name)


# ── Intent result ─────────────────────────────────────────────────────────────

@dataclass
class IntentResult:
    """Rich intent object returned by classify_intent_full()."""
    intent_type: str           # "CHITCHAT" | "BROWSE" | "CLARIFY" | "CONSULT" | "GENERATE" | "SYNTHESIS"
    output_type: str           # "pitch" | "email" | "summary" | "chat" | "synthesis"
    include_email: bool        # True only when explicit email keywords detected
    include_deck: bool         # True only when explicit deck/pptx keywords detected
    client_info: ClientInfo | None = None   # populated when client/company hints given

    # ── Extended fields (action-intent classification) ────────────────────────
    secondary_intent: str | None = None     # e.g. "CONSULT" when primary is "SYNTHESIS"
    target_domain: str | None = None        # extracted independently: "fintech", "hospital", etc.
    requested_capabilities: list = field(default_factory=list)  # e.g. ["fraud detection", "GPS tracking"]
    email_template_variant: str = "TEMPLATE_A"  # "TEMPLATE_A" | "TEMPLATE_B" | "TEMPLATE_C" | "TEMPLATE_D"
    confidence: float = 1.0                 # 0.0–1.0; <0.70 triggers semantic fallback
    classification_source: str = "rules"    # "rules" | "semantic_llm" | "fallback"


# ── Public API ─────────────────────────────────────────────────────────────────

def classify_intent(user_request: str) -> str:
    """Returns one of: 'pitch' | 'email' | 'summary' | 'chat' | 'synthesis'"""
    return classify_intent_full(user_request).output_type


def classify_intent_full(user_request: str) -> IntentResult:
    """
    Classifies user request into one of the 6 intent categories and extracts
    structured metadata.

    Phases:
      1. CHITCHAT   — greetings, thanks, small talk
      2. CLARIFY    — insufficient information to determine any task
      3. SYNTHESIS  — action-verb triggered; capability adaptation/application
      4. BROWSE     — broad library discovery without a specific target
      5. GENERATE   — existing use-case lookup or structured deliverable
      6. CONSULT    — explanation / advice / positioning (no use case request)
      7. Semantic LLM fallback for genuinely ambiguous inputs
      8. Default → CONSULT
    """
    raw_text = user_request.lower().strip()

    # Strip leading greeting prefixes so they don't break downstream patterns
    text = re.sub(
        r"^(hi|hey|hello|good morning|good afternoon|good evening)"
        r"\s*(team|there|econz|all|bot|assistant)?\s*[,.\-]*\s*",
        "",
        raw_text,
    ).strip()

    # ── Extract structural metadata (independent of intent) ──────────────────
    client_info  = extract_client_info(user_request)
    company_name = extract_company_name(user_request)
    target_domain = _extract_target_domain(text)
    requested_caps = _extract_requested_capabilities(text)
    include_email  = _has_email_keywords(text)
    include_deck   = _has_deck_keywords(text)

    # ── Extract email template variant if email requested ────────────────────
    from src.retrieval.email_template_retriever import classify_template_variant
    email_template_variant = classify_template_variant(text) if include_email else "TEMPLATE_A"

    def _apply_flags(res: IntentResult) -> IntentResult:
        res.include_email = include_email
        res.include_deck  = include_deck
        res.email_template_variant = email_template_variant
        if include_email and res.output_type == "chat":
            res.output_type = "email"
            if res.intent_type in ("CONSULT", "CLARIFY"):
                res.intent_type = "GENERATE"
        return res

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 1: CHITCHAT
    # ─────────────────────────────────────────────────────────────────────────
    if _is_chitchat(raw_text):
        return IntentResult(
            intent_type="CHITCHAT",
            output_type="chat",
            include_email=False,
            include_deck=False,
            confidence=1.0,
            classification_source="rules",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 2: CLARIFY — insufficient information
    # A query is CLARIFY if it has NO actionable task (no domain, no deliverable,
    # no use-case request, no capability question) AND is too short/vague.
    # ─────────────────────────────────────────────────────────────────────────
    clarify_result = _check_clarify(text, raw_text, user_request, company_name, client_info)
    if clarify_result is not None:
        clarify_result.client_info   = client_info if (client_info and client_info.has_data) else None
        clarify_result.target_domain = target_domain
        return _apply_flags(clarify_result)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 3: SYNTHESIS — action-verb triggered (NOT domain-list triggered)
    # Detects the user's intent to APPLY / ADAPT / LEVERAGE / COMBINE capabilities
    # to create a NEW application.  Domain is extracted separately.
    # ─────────────────────────────────────────────────────────────────────────
    synthesis_result = _check_synthesis(text, raw_text)
    if synthesis_result is not None:
        synthesis_result.client_info    = client_info if (client_info and client_info.has_data) else None
        synthesis_result.target_domain  = target_domain
        synthesis_result.requested_capabilities = requested_caps
        # Multi-intent: if query also contains a factual/advisory part → secondary CONSULT
        if _has_factual_component(text):
            synthesis_result.secondary_intent = "CONSULT"
        return _apply_flags(synthesis_result)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 4: BROWSE — broad library discovery (no specific target domain/problem)
    # ─────────────────────────────────────────────────────────────────────────
    browse_result = _check_browse(text)
    if browse_result is not None:
        browse_result.client_info   = client_info if (client_info and client_info.has_data) else None
        return _apply_flags(browse_result)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 5: GENERATE — existing use case retrieval OR structured deliverable
    # ─────────────────────────────────────────────────────────────────────────
    generate_result = _check_generate(text, raw_text, include_email, include_deck)
    if generate_result is not None:
        generate_result.client_info   = client_info if (client_info and client_info.has_data) else None
        generate_result.target_domain = target_domain
        generate_result.requested_capabilities = requested_caps
        return _apply_flags(generate_result)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 6: CONSULT — explanation / advice / positioning (no use case request)
    # ─────────────────────────────────────────────────────────────────────────
    consult_result = _check_consult(text)
    if consult_result is not None:
        consult_result.client_info    = client_info if (client_info and client_info.has_data) else None
        consult_result.target_domain  = target_domain
        consult_result.requested_capabilities = requested_caps
        return _apply_flags(consult_result)

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 7: Semantic LLM fallback for ambiguous inputs
    # ─────────────────────────────────────────────────────────────────────────
    try:
        sem_result = _semantic_classify(user_request)
        if sem_result is not None:
            sem_result.client_info    = client_info if (client_info and client_info.has_data) else None
            sem_result.target_domain  = sem_result.target_domain or target_domain
            sem_result.requested_capabilities = sem_result.requested_capabilities or requested_caps
            return _apply_flags(sem_result)
    except Exception as e:
        print(f"[classifier] Semantic LLM fallback failed ({e}), using default CONSULT.")

    # ─────────────────────────────────────────────────────────────────────────
    # Phase 8: Default → CONSULT
    # ─────────────────────────────────────────────────────────────────────────
    default_result = IntentResult(
        intent_type="CONSULT",
        output_type="email" if include_email else "chat",
        include_email=include_email,
        include_deck=include_deck,
        client_info=client_info if (client_info and client_info.has_data) else None,
        target_domain=target_domain,
        requested_capabilities=requested_caps,
        email_template_variant=email_template_variant,
        confidence=0.50,
        classification_source="fallback",
    )
    return default_result


# =============================================================================
# Phase helper functions
# =============================================================================

# ── Phase 1: CHITCHAT ─────────────────────────────────────────────────────────

_CHITCHAT_EXACT = {
    "hi", "hello", "hey", "hi team", "hey team", "hello team",
    "good morning", "good afternoon", "good evening", "howdy",
    "how's it going", "how is it going", "how are you", "what's up", "sup",
    "thanks", "thank you", "thx", "thanks team", "thank you team",
    "who are you", "what are you", "what can you do", "help",
    "bye", "goodbye", "see you", "see ya", "cheers",
}

_CHITCHAT_PATTERNS = [
    r"^(?:hi|hey|hello|good morning|good afternoon|good evening)(?:\s+(?:team|there|econz|all|bot|assistant))?[!.]*$",
    r"^(?:thanks|thank you|thx)(?:\s+(?:a lot|very much|team|so much))?[!.]*$",
    r"^(?:how are you|how's it going|how is it going|how do you do)[?.]*$",
    r"^(?:who are you|what can you do)[?.]*$",
]

def _is_chitchat(raw_text: str) -> bool:
    return raw_text in _CHITCHAT_EXACT or any(re.match(p, raw_text) for p in _CHITCHAT_PATTERNS)


# ── Phase 2: CLARIFY ──────────────────────────────────────────────────────────
# CLARIFY is based on INSUFFICIENT INFORMATION, not a fixed phrase list.
# Triggers when:
#   a) Bare action verbs with no domain/task context
#   b) Lone company/client name with no actionable request
#   c) Short undirected statements unrelated to business tasks

# Bare-verb clarify: these trigger CLARIFY only when the whole query is just the verb
_CLARIFY_BARE_VERBS = {
    "pitch", "draft", "write", "generate", "create", "sell", "help",
    "prepare", "build", "make", "send", "share", "go", "start",
}

# Short vague connective phrases (not business-task queries)
_CLARIFY_PATTERNS = [
    # "we have a meeting tomorrow", "i have a call with", "meeting with client"
    r"^(?:we|i)\s+have\s+(?:a\s+)?(?:meeting|call|presentation|demo|session)\b",
    r"^(?:meeting|call|appointment)\s+with\b",
    # "help me" with no following task
    r"^help\s+me\s*[.!?]*$",
    # "can you help" with no domain/task
    r"^can\s+you\s+help\s*[.!?]*$",
    # "suggest something" / "give me something"
    r"^(?:suggest|recommend)\s+something\s*[.!?]*$",
    # "what should i pitch?" with no target
    r"^what\s+should\s+(?:i|we)\s+pitch\s*[.!?]*$",
    r"^what\s+can\s+(?:i|we)\s+pitch\s*[.!?]*$",
    # "show me what we have" with no qualifier
    r"^show\s+me\s+what\s+(?:we\s+)?have\s*[.!?]*$",
    # "what do we have to pitch"
    r"^what\s+(?:do\s+we\s+have|is\s+available)\s+to\s+pitch\s*[.!?]*$",
    r"^what\s+can\s+(?:we\s+)?sell\s*[.!?]*$",
    r"^do\s+we\s+have\s+any\s+pitches?\s*[.!?]*$",
]

def _check_clarify(
    text: str,
    raw_text: str,
    user_request: str,
    company_name: str | None,
    client_info: ClientInfo,
) -> IntentResult | None:

    # a) Bare verb only (e.g. "pitch", "draft")
    if text in _CLARIFY_BARE_VERBS:
        return IntentResult(
            intent_type="CLARIFY",
            output_type="chat",
            include_email=False,
            include_deck=False,
            confidence=1.0,
            classification_source="rules",
        )

    # b) Pattern-based vague queries
    if any(re.search(p, text) for p in _CLARIFY_PATTERNS):
        return IntentResult(
            intent_type="CLARIFY",
            output_type="chat",
            include_email=False,
            include_deck=False,
            confidence=0.90,
            classification_source="rules",
        )

    # c) Lone company name / client tag with no actionable request
    _ACTIONABLE_WORDS = {
        "use case", "use cases", "pitch", "email", "deck", "fraud", "kyc",
        "cloud", "migration", "ai", "llm", "workspace", "banking", "fintech",
        "how", "what", "why", "which", "where", "when", "explain", "help me with",
        "can you", "could you", "please", "generate", "create", "summarize",
        "healthcare", "hospital", "logistics", "manufacturing", "apply", "adapt",
    }
    has_company = bool(company_name or (client_info and client_info.has_data))
    has_actionable = any(kw in text for kw in _ACTIONABLE_WORDS)
    # Short 1-4 word queries with only a company name → CLARIFY
    if has_company and not has_actionable and len(text.split()) <= 4:
        return IntentResult(
            intent_type="CLARIFY",
            output_type="chat",
            include_email=False,
            include_deck=False,
            confidence=0.85,
            classification_source="rules",
        )

    return None


# ── Phase 3: SYNTHESIS ────────────────────────────────────────────────────────
# SYNTHESIS is detected from ACTION VERBS / INTENT SIGNALS, NOT from domain lists.
# The key question is: "Is the user asking for a NEW application / capability adaptation?"
#
# Core SYNTHESIS action verbs:
#   apply, adapt, leverage, use (capabilities) to improve/build/create,
#   how could/can/might (capabilities) help/support/benefit/improve,
#   where could (capabilities) be applied,
#   what could we build/create (using capabilities),
#   combine, brainstorm, synthesize, ideate
#
# SYNTHESIS does NOT require the domain to be non-library.
# "How could Econz capabilities help fintech?" → SYNTHESIS (new application exploration)
# "What new applications could Econz support in fintech?" → SYNTHESIS

_SYNTHESIS_EXACT = {
    "synthesize", "brainstorm", "ideate", "ideation",
    "new use case", "new use cases", "novel use case", "novel application",
    "cross-sell", "cross sell", "cross-selling",
    "combine capabilities", "combine econz", "cross-domain", "cross domain",
}

# Action-verb based synthesis patterns — no hardcoded domain list
_SYNTHESIS_ACTION_PATTERNS = [

    # ── Capability APPLICATION / ADAPTATION verbs ──────────────────────────
    # "how could/can/might/would [X] capabilities [be used to / help / improve / support / ...]"
    r"how\s+(?:could|can|might|would)\s+.{0,80}\bcapabilit(?:y|ies)\b.{0,120}\b(?:be\s+used|help|improve|support|enhance|benefit|transform|assist|be\s+applied|work|contribute)\b",

    # "how could/can/might/would Econz help [domain]"  (capabilities implied)
    r"how\s+(?:could|can|might|would)\s+(?:\w+\s+){0,4}(?:econz|we|our\s+(?:ai|solution|system|platform|product|tool|service))\s+help\b",

    # "how could/can/might/would [X] be used to [improve/build/create/support] [context]"
    r"how\s+(?:could|can|might|would)\s+.{0,60}\bused\s+to\s+(?:improve|build|create|support|enhance|transform|assist)\b",

    # "what could/can Econz capabilities do for [context]"
    r"(?:what|where)\s+could\s+.{0,60}\bcapabilit(?:y|ies)\b.{0,80}\b(?:do\s+for|be\s+used\s+in|be\s+applied\s+to|support|help)\b",

    # "apply [X] capabilities to [any target]" — domain-agnostic
    r"\b(?:apply|adapt|extend|deploy|use)\b.{0,60}\bcapabilit(?:y|ies)\b.{0,80}\b(?:to|for|in|towards)\b",

    # "apply Econz to [any target]"
    r"\b(?:apply|adapt|extend|deploy|leverage|use)\s+(?:econz|our|this|these|the)\b.{0,60}\b(?:to|for|in)\b",

    # "leverage [X] capabilities for [any target]"
    r"\bleverag(?:e|ing)\b.{0,60}\bcapabilit(?:y|ies)\b",
    r"\bleverag(?:e|ing)\b.{0,60}\bfor\b",

    # "existing capabilities ... leveraged/applied/adapted/deployed"
    r"(?:existing\s+)?(?:econz\s+)?(?:our\s+)?capabilit(?:y|ies)\b.{0,80}\b(?:leveraged?|utilised?|utilized?|applied|adapted|extended|deployed)\b",

    # "capabilities ... be used/applied/help in/for [context]"
    r"\bcapabilit(?:y|ies)\b.{0,100}\b(?:be\s+used|be\s+applied|help|improve|support|enhance|assist|benefit)\b.{0,120}\b(?:for|in|to|with)\b",

    # "combine [X] capabilities"  or  "combine [X] and [Y] for [target]"
    r"\bcombine\b.{0,80}\bcapabilit(?:y|ies)\b",
    r"\bcombine\b.{0,60}\b(?:and|with)\b.{0,60}\b(?:for|to|in)\b",

    # "where could [X] be applied in [domain]"
    r"\bwhere\s+could\b.{0,80}\b(?:be\s+applied|be\s+used|help|support)\b",

    # "what new applications / solutions / use cases could [X] support / offer"
    r"\bnew\s+(?:application|use\s*case|solution|approach|workflow|product|feature)s?\b.{0,60}\b(?:for|in|to|using|with|across)\b",
    r"\b(?:new|novel|creative)\s+(?:\w+\s+){0,3}(?:use\s*case|application|solution)\b",

    # "what could we build / create using [capabilities]"
    r"\bwhat\s+(?:could|can|might)\s+(?:we|i|econz)\s+(?:build|create|develop|design|implement|offer|provide)\b",

    # "what new ideas / applications can be created using [capabilities]"
    r"\bnew\s+(?:idea|opportunity|application|use\s*case)s?\b.{0,60}\b(?:using|with|from|based\s+on)\b",

    # "explore new applications / opportunities"
    r"\bexplore\s+(?:new|novel|potential|possible)\s+(?:use\s*case|application|opportunity|solution)s?\b",

    # "synthesize / brainstorm / ideate"
    r"\bsynthesize\b",
    r"\bbrainstorm\b",
    r"\bideate\b|\bideation\b",

    # "cross-domain / cross-vertical / cross-sell"
    r"\bcross[- ]?(?:domain|vertical|sell|selling|industry)\b",

    # "how might [capabilities] transform [industry]"
    r"\bhow\s+(?:might|would|could|can)\s+.{0,80}\b(?:transform|revolutionize|modernize|disrupt|accelerate)\b",

    # Multi-intent trigger: "what capabilities does Econz have AND how could they be used"
    r"\band\s+how\s+(?:could|can|might|would)\s+(?:they|it|these|those|this)\s+be\s+(?:used|applied|leveraged|deployed)\b",
    # "how could they help / support / benefit [domain]" — second clause in multi-intent
    r"\band\s+how\s+(?:could|can|might|would)\s+(?:they|it|these|those|this)\s+(?:help|support|benefit|improve|enhance|transform)\b",

    # "what could Econz do in [any domain]" — open-ended capability application
    r"\bwhat\s+(?:could|can|might)\s+(?:econz|we|our\s+(?:ai|solution|system|platform))\s+do\s+(?:for|in|to|with)\b",

    # "how to apply / use [X] in [domain]"
    r"\bhow\s+to\s+(?:apply|use|adapt|leverage|deploy|extend)\b.{0,60}\b(?:capabilit|solution|platform|system|tool|feature)\w*\b",
]

# Factual-only guard: these queries look like synthesis triggers but are actually CONSULT
# "What are Econz's AI capabilities?" → CONSULT  (inventory question, not new-app request)
# "What capabilities does Econz have for hospitals?" → CONSULT (capability explanation)
_SYNTHESIS_FACTUAL_GUARD = [
    # "what are Econz's [AI/genai/all] capabilities"  (pure inventory)
    r"^what\s+(?:are|is)\s+(?:econz(?:'s)?|our|the)\s+(?:ai\s+|genai\s+|all\s+|existing\s+)?capabilit",
    # "what capabilities does Econz have [for / in / with]"
    r"^what\s+(?:capabilities|features|solutions?|services?)\s+does\s+(?:econz|we|our\s+(?:company|team|platform))\s+(?:have|offer|provide|support)",
    # "explain / describe / tell me about FIN-001"
    r"^(?:explain|describe|summari[sz]e|tell\s+me\s+about)\s+(?:fin|cld|ai|gw)-\d+",
    # "what does FIN-006 provide"
    r"^what\s+(?:does|do)\s+(?:fin|cld|ai|gw)-\d+",
    # "which fintech/cloud/ai use cases [do we have / exist]"  (library lookup)
    r"^which\s+(?:fintech|cloud|ai|genai|workspace|google)\s+use\s*cases?\s+(?:do\s+we\s+have|exist|are\s+available)",
    # "what capabilities does Econz have for hospitals" → CONSULT not SYNTHESIS
    r"^what\s+(?:capabilities|features|solutions?|products?|tools?)\s+does\s+(?:econz|we)\s+(?:have|offer|provide)\s+(?:for|in|to)\b",
    # "does Econz have [capability] for [domain]"
    r"^(?:does|do)\s+(?:econz|we)\s+(?:have|offer|support|provide)\b",
]

def _check_synthesis(text: str, raw_text: str) -> IntentResult | None:
    # Exact matches
    if raw_text in _SYNTHESIS_EXACT:
        return IntentResult(
            intent_type="SYNTHESIS",
            output_type="synthesis",
            include_email=False,
            include_deck=False,
            confidence=1.0,
            classification_source="rules",
        )

    # Check factual guard FIRST — these look like synthesis but are CONSULT
    is_factual = any(re.search(p, text) for p in _SYNTHESIS_FACTUAL_GUARD)
    if is_factual:
        return None  # will fall through to CONSULT

    # Action-verb pattern matching
    matched = any(re.search(p, text) for p in _SYNTHESIS_ACTION_PATTERNS)
    if matched:
        secondary = "CONSULT" if _has_factual_component(text) else None
        return IntentResult(
            intent_type="SYNTHESIS",
            output_type="synthesis",
            include_email=False,
            include_deck=False,
            secondary_intent=secondary,
            confidence=0.90,
            classification_source="rules",
        )

    return None


# ── Phase 4: BROWSE ───────────────────────────────────────────────────────────
# BROWSE = broad library discovery without a specific target.
# Requires NO specific domain qualifier. If a domain is present → GENERATE.

_BROWSE_PATTERNS = [
    r"what\s+(?:industries|verticals|sectors)\s+do\s+we\s+(?:have|cover|support|offer)",
    r"what\s+do\s+we\s+cover\b",
    r"list\s+(?:our\s+)?(?:verticals?|sectors?|industries)",
    r"list\s+(?:our\s+|all\s+)?use\s*cases?(?:\s*[?!.]?\s*$|\s+available|\s+in\s+(?:our|the)\s+library)",
    r"what\s+are\s+(?:our\s+)?(?:verticals?|sectors?|industries)",
    r"what\s+industries\s+do\s+we\s+have\s+use\s*cases?\s+for\b",
    r"what\s+all\s+the\s+related\s+industry\s+do\s+we\s+have",
    r"what\s+verticals?\s+do\s+we\s+have\b",
    r"list\s+all\s+use\s*cases?\b",
    r"show\s+(?:me\s+)?all\s+use\s*cases?\b",
    r"(?:may\s+i\s+know|what\s+are)\s+all\s+the\s+use\s*cases?(?:\s+available)?",
    r"show\s+(?:me\s+)?(?:our\s+)?(?:use\s+case\s+)?library\b",
    r"(?:browse|explore)\s+(?:the\s+|our\s+)?(?:library|catalog|catalogue|use\s+case\s+library)\b",
    # "what use cases do we have" without domain qualifier (bare)
    r"what\s+use\s*cases?\s+do\s+we\s+(?:have|cover|support|offer)(?:\s*[?!.]?\s*$|\s+available)",
    # "show me all Econz use cases"
    r"show\s+me\s+(?:all\s+)?(?:econz\s+)?use\s*cases?\s*[?!.]?\s*$",
    # "what are all use cases"
    r"what\s+are\s+all\s+(?:the\s+)?use\s*cases?\s*[?!.]?\s*$",
]



# Domains that, if present, signal GENERATE not BROWSE
_DOMAIN_SIGNALS = re.compile(
    r"\b(?:fintech|finance|financial|payment|bank|banking|fraud|kyc|aml|credit|"
    r"ai|genai|llm|gemini|vertex|cloud|gcp|aws|migration|kubernetes|"
    r"workspace|gmail|drive|meet|docs|sheets|"
    r"healthcare|hospital|clinic|patient|medical|"
    r"logistic|logistics|supply\s+chain|warehouse|freight|transport|"
    r"manufacturing|factory|plant|retail|e.commerce|education|university|"
    r"aviation|airport|energy|construction|telecom|agriculture|automotive)\b",
    re.IGNORECASE,
)

def _check_browse(text: str) -> IntentResult | None:
    matched = any(re.search(p, text) for p in _BROWSE_PATTERNS)

    # Fallback: generic "use cases / verticals / industries" with "list/what/which" but no domain
    if not matched:
        has_catalog_word = bool(re.search(r"\b(?:use\s*cases?|verticals?|industries|sectors?|catalog)\b", text))
        has_discovery_verb = bool(re.search(r"\b(?:what|list|show|browse|explore|catalog)\b", text))
        if has_catalog_word and has_discovery_verb:
            matched = True

    if not matched:
        return None

    # If a specific domain is mentioned, this is GENERATE, not BROWSE
    if _DOMAIN_SIGNALS.search(text):
        return None

    return IntentResult(
        intent_type="BROWSE",
        output_type="chat",
        include_email=False,
        include_deck=False,
        confidence=0.95,
        classification_source="rules",
    )


# ── Phase 5: GENERATE ─────────────────────────────────────────────────────────
# GENERATE = wants to RETRIEVE EXISTING use cases OR produce a structured deliverable.
# Key signal: retrieving from the library ("give me", "show me", "what are our X use cases"),
# OR requesting a deliverable (pitch card, email, deck) with sufficient context.

_GENERATE_EXACT_RETRIEVAL = {
    "what are our fintech use cases",
    "which fintech use cases exist",
    "our fintech use cases",
    "fintech use cases",
    "ai use cases",
    "cloud use cases",
    "workspace use cases",
    "genai use cases",
}

# Explicit retrieval-of-existing-use-cases patterns
_USE_CASE_RETRIEVAL_PATTERNS = [
    # "give me / show me / find me / fetch me / list / share use cases [for domain]"
    r"(?:give|show|find|fetch|get|pull|list|provide|share)\s+(?:me\s+)?(?:some\s+|all\s+|the\s+)?(?:relevant\s+|related\s+|available\s+)?use\s*cases?",
    # "any use cases for / to pitch?"
    r"(?:any|are\s+there\s+(?:any)?)\s+use\s*cases?\s+(?:for|that|to|we\s+can|that\s+can\s+be)",
    # "i want / need / looking for use cases"
    r"(?:i\s+want|i\s+need|looking\s+for|i'm\s+looking\s+for)\s+(?:some\s+|a\s+few\s+)?use\s*cases?",
    # "use cases for [company/sector/industry]"
    r"use\s*cases?\s+for\s+(?:the\s+|a\s+|an\s+|this\s+)?(?:\w+\s+){0,3}(?:company|client|prospect|firm|sector|industry|domain|space|vertical|business|\w+)",
    # "what use cases can be pitched / used / applied"
    r"(?:what|which)\s+use\s*cases?\s+(?:can|could|would|might)\s+(?:be\s+)?(?:pitch(?:ed)?|used|applied|relevant|work|fit|suit)",
    # "use cases that can be pitched"
    r"use\s*cases?\s+(?:that|which)\s+can\s+be\s+(?:pitched|used|applied|presented|offered)",
    # "use cases we can pitch / present"
    r"use\s*cases?\s+(?:we\s+)?(?:can|could)\s+(?:pitch|present|offer|use|apply)",
    # "[domain] use cases" — domain keyword right before "use cases"
    r"\b(?:fintech|finance|financial|banking|payment|fraud|kyc|aml|credit|"
    r"ai|genai|llm|cloud|gcp|migration|workspace|gmail|drive|"
    r"healthcare|hospital|logistics|manufacturing|retail|education|aviation|"
    r"energy|construction|telecom|automotive|field\s+operations)\s+use\s*cases?\b",
    # "what use cases do we have for [domain]"
    r"what\s+use\s*cases?\s+do\s+we\s+have\s+for\b",
    # "what are the / some use cases for [X]"
    r"what\s+(?:are\s+(?:the\s+|some\s+)?|is\s+(?:a\s+)?)use\s*cases?\s+(?:for|in|about|regarding|related\s+to)",
    # "what are our [domain] use cases" — the critical pattern the old classifier missed
    r"what\s+are\s+(?:our\s+|the\s+|some\s+)?(?:\w+\s+){0,3}use\s*cases?\b",
    # "which [domain] use cases exist / are available / do we have"
    r"which\s+(?:\w+\s+){0,3}use\s*cases?\s+(?:exist|are\s+available|do\s+we\s+have)\b",
    # "[domain] use cases" bare at end of sentence
    r"^(?:\w+\s+){0,4}use\s*cases?\s*[?!.]?\s*$",
    # "show me [domain] use cases" / "find [domain] use cases"
    r"(?:show|find|get|fetch)\s+(?:me\s+)?(?:\w+\s+){0,3}use\s*cases?\b",
    # "relevant use cases for [X]"
    r"relevant\s+use\s*cases?\s+(?:for|in|about)\b",
    # "case studies for [domain]"
    r"case\s+studi(?:es|y)\s+(?:for|in|about|related\s+to)\b",
]

# Deliverable generation: verb + deliverable noun pairs (with sufficient context)
_GENERATE_VERBS = re.compile(
    r"\b(?:generate|create|produce|build|make|draft|write|send|prepare)\b"
)
_DELIVERABLE_NOUNS = re.compile(
    r"\b(?:pitch|deck|email|one-slide|1-slide|summary|brief|presentation|slides|outreach)\b"
)
_IMPERATIVE_DELIVERABLE = re.compile(
    r"^(?:write|create|build|make|generate|draft|send|prepare)\b"
)

def _check_generate(
    text: str,
    raw_text: str,
    include_email: bool,
    include_deck: bool,
) -> IntentResult | None:

    # Exact matches
    if raw_text in _GENERATE_EXACT_RETRIEVAL:
        return IntentResult(
            intent_type="GENERATE",
            output_type="pitch",
            include_email=include_email,
            include_deck=include_deck,
            confidence=1.0,
            classification_source="rules",
        )

    # Retrieval patterns for existing use cases
    for pat in _USE_CASE_RETRIEVAL_PATTERNS:
        if re.search(pat, text):
            print(f"[classifier] USE_CASE_RETRIEVAL pattern matched -> GENERATE")
            output_type = _derive_output_type(text, include_email, include_deck)
            return IntentResult(
                intent_type="GENERATE",
                output_type=output_type,
                include_email=include_email,
                include_deck=include_deck,
                confidence=0.90,
                classification_source="rules",
            )

    # Deliverable generation: "generate a pitch", "draft an email", "make a deck"
    has_deliverable_verb = bool(_GENERATE_VERBS.search(text))
    has_deliverable_noun = bool(_DELIVERABLE_NOUNS.search(text))

    if (has_deliverable_verb and has_deliverable_noun) or include_email or include_deck:
        # Ensure there's some domain/context — bare "create a pitch" without ANY context → CLARIFY
        has_context = bool(_DOMAIN_SIGNALS.search(text)) or bool(re.search(r"for\s+\w+", text))
        if has_context or include_email or include_deck:
            output_type = _derive_output_type(text, include_email, include_deck)
            return IntentResult(
                intent_type="GENERATE",
                output_type=output_type,
                include_email=include_email,
                include_deck=include_deck,
                confidence=0.85,
                classification_source="rules",
            )

    # Imperative pitch with target: "pitch our AI to PayPal"
    if _IMPERATIVE_DELIVERABLE.search(text):
        has_target = bool(
            re.search(r"\b(?:to|for|about|on|regarding)\b", text) and
            len(text.split()) >= 4
        )
        if has_target:
            output_type = _derive_output_type(text, include_email, include_deck)
            return IntentResult(
                intent_type="GENERATE",
                output_type=output_type,
                include_email=include_email,
                include_deck=include_deck,
                confidence=0.80,
                classification_source="rules",
            )

    # "pitch our [X] to [target]"
    if (re.search(r"\bpitch\s+(?:our|this|the)\b", text) or \
       re.search(r"\bpitch\s+to\b|\bpitch\s+for\b|\bpitch\s+this\s+to\b", text)) and not re.search(r"\b(?:what\s+is\s+a\s+good\s+angle|how\s+(?:should|can|do|would)\s+(?:i|we)\s+position|how\s+should\s+(?:i|we)\s+pitch)\b", text):
        output_type = _derive_output_type(text, include_email, include_deck)
        return IntentResult(
            intent_type="GENERATE",
            output_type=output_type,
            include_email=include_email,
            include_deck=include_deck,
            confidence=0.85,
            classification_source="rules",
        )

    return None


def _derive_output_type(text: str, include_email: bool, include_deck: bool) -> str:
    if include_email:
        return "email"
    if include_deck:
        return "pitch"  # deck maps to pitch output_type
    if re.search(r"\b(?:summar(?:y|ize)|brief|overview)\b", text):
        return "summary"
    return "pitch"


# ── Phase 6: CONSULT ──────────────────────────────────────────────────────────
# CONSULT = ask/explain/advice about Econz or a capability; NO use case request.

_CONSULT_PATTERNS = [
    # "what are Econz's [AI/all] capabilities"
    r"\bwhat\s+(?:are|is)\s+(?:econz(?:'s)?|our|the)\s+(?:ai\s+|genai\s+|all\s+)?capabilit",
    # "what capabilities does Econz have [for/in...]"
    r"\bwhat\s+(?:capabilities|features|solutions?|services?|products?|tools?)\s+does\s+(?:econz|we|our\s+(?:company|platform))\s+(?:have|offer|provide|support)",
    # "what does FIN-006 / CLD-001 provide / do"
    r"\bwhat\s+(?:does|do)\s+(?:fin|cld|ai|gw)-\d+",
    # "explain / describe / tell me about [doc-id or topic]"
    r"\b(?:explain|describe|summari[sz]e|tell\s+me\s+about)\b",
    # "what is [our approach / the solution / a capability] for [topic]"
    r"\bwhat\s+is\s+(?:our|the|econz(?:'s)?)\s+(?:approach|solution|capability|methodology|strategy)\s+(?:for|to|on)\b",
    # "how should/can/do/would we position/frame/approach/pitch [topic]"
    r"\bhow\s+(?:should|can|do|would)\s+(?:i|we)\s+(?:position|frame|approach|talk\s+about)\b",
    r"\bhow\s+to\s+(?:position|frame|approach)\b",
    # "what is a good angle for [topic]"
    r"\bwhat(?:'s|\s+is)\s+(?:a\s+|an\s+|the\s+)?(?:good|best|strategic|right)\s+angle\b",
    # "what are the key differentiators / proof points / features"
    r"\bwhat\s+are\s+the\s+key\s+(?:differentiators?|proof\s*points?|features?|benefits?)\b",
    # "can you explain / do we have experience with"
    r"\bcan\s+(?:we|you)\s+explain\b",
    r"\bdo\s+we\s+have\s+experience\s+with\b",
    # "which of our case studies / solutions fits [target]"
    r"\bwhich\s+(?:of\s+our\s+)?(?:case\s*studi|solution|use\s*case)s?\s+(?:fits?|work|suit|match|would\s+work)\b",
    # "what do you know about [topic]"
    r"\bwhat\s+do\s+(?:you|we)\s+know\s+about\b",
    # "what capabilities does Econz have for [domain]" — this is CONSULT not SYNTHESIS
    r"\bwhat\s+(?:capabilities|features|products?|tools?|solutions?)\s+does\s+(?:econz|we)\s+(?:have|offer|provide)\s+(?:for|in|to)\b",
    # "does Econz have [X] for [domain]" — capability check
    r"\bdoes\s+(?:econz|we)\s+(?:have|offer|support|provide)\b",
]

def _check_consult(text: str) -> IntentResult | None:
    if any(re.search(p, text) for p in _CONSULT_PATTERNS):
        return IntentResult(
            intent_type="CONSULT",
            output_type="chat",
            include_email=False,
            include_deck=False,
            confidence=0.85,
            classification_source="rules",
        )
    return None


# ── Phase 7: Semantic LLM fallback ────────────────────────────────────────────
# Only called for genuinely ambiguous inputs that didn't match any phase above.

_SEMANTIC_SYSTEM_PROMPT = """You are an intent classifier for a B2B sales intelligence RAG system.

Classify the user query into exactly ONE of these intents:
- CHITCHAT: Greetings, thanks, small talk — no business task
- CLARIFY: Query is too vague to determine a task (no domain, no deliverable, no capability question)
- BROWSE: Wants to browse/discover the use case library broadly — no specific domain/problem
- GENERATE: Wants EXISTING/RELEVANT use cases from the library for a specific domain/problem, or wants a structured deliverable (pitch, email, deck)
- SYNTHESIS: Wants to APPLY/ADAPT/COMBINE/LEVERAGE capabilities to CREATE a NEW application — detected from action verbs, NOT domain
- CONSULT: Wants explanation/advice about Econz capabilities or positioning — no use case request

Semantic boundary:
- "What use cases do we have for fintech?" → GENERATE (existing library lookup)
- "How could Econz capabilities help fintech?" → SYNTHESIS (new application exploration)
- "What are Econz's AI capabilities?" → CONSULT (explanation, no use case request)

Also extract:
- secondary_intent: if the query has two intents (e.g. CONSULT + SYNTHESIS), list the secondary one
- target_domain: the industry/domain mentioned (null if unknown or not mentioned)
- requested_capabilities: list of specific capabilities or topics mentioned
- confidence: 0.0-1.0

Return ONLY valid JSON:
{
  "intent": "CHITCHAT"|"CLARIFY"|"BROWSE"|"GENERATE"|"SYNTHESIS"|"CONSULT",
  "secondary_intent": null|"CHITCHAT"|"CLARIFY"|"BROWSE"|"GENERATE"|"SYNTHESIS"|"CONSULT",
  "target_domain": "<string or null>",
  "requested_capabilities": ["<capability 1>", "<capability 2>"],
  "confidence": <float 0.0-1.0>,
  "reasoning": "<one sentence>"
}"""

_INTENT_TO_OUTPUT_TYPE = {
    "GENERATE": "pitch",
    "SYNTHESIS": "synthesis",
    "BROWSE": "chat",
    "CONSULT": "chat",
    "CLARIFY": "chat",
    "CHITCHAT": "chat",
}

def _semantic_classify(user_request: str) -> IntentResult | None:
    """Lightweight Gemini call for ambiguous queries."""
    try:
        from src.utils.gemini_client import get_gemini_client
        t0 = time.perf_counter()
        client = get_gemini_client()
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=f"USER_QUERY:\n{user_request}",
            config={
                "system_instruction": _SEMANTIC_SYSTEM_PROMPT,
                "response_mime_type": "application/json",
            },
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        raw = response.text.strip()
        raw = re.sub(r"^`(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*`$", "", raw)
        parsed = json.loads(raw)
        intent = parsed.get("intent", "CONSULT")
        confidence = float(parsed.get("confidence", 0.70))
        print(
            f"[classifier] Semantic LLM: intent={intent} conf={confidence:.2f} "
            f"latency={latency_ms:.0f}ms | {parsed.get('reasoning', '')}"
        )
        return IntentResult(
            intent_type=intent,
            output_type=_INTENT_TO_OUTPUT_TYPE.get(intent, "chat"),
            include_email=False,
            include_deck=False,
            secondary_intent=parsed.get("secondary_intent"),
            target_domain=parsed.get("target_domain"),
            requested_capabilities=parsed.get("requested_capabilities", []),
            confidence=confidence,
            classification_source="semantic_llm",
        )
    except Exception as e:
        print(f"[classifier] _semantic_classify failed: {e}")
        return None


# =============================================================================
# Utility helpers
# =============================================================================

def _has_email_keywords(text: str) -> bool:
    return bool(re.search(
        r"\b(?:email|cold\s+email|cold\s+outreach|outreach|subject\s+line|"
        r"write\s+an\s+email|send\s+an\s+email|email\s+version|email\s+draft|"
        r"draft\s+an\s+email|eml)\b",
        text,
    ))


def _has_deck_keywords(text: str) -> bool:
    return bool(re.search(
        r"\b(?:deck|pptx|presentation|slides|slide\s+deck|make\s+a\s+deck|"
        r"powerpoint|one[- ]slide\s+deck|1[- ]slide\s+deck)\b",
        text,
    ))


def _has_factual_component(text: str) -> bool:
    """Returns True if the query also contains a factual/explanatory component."""
    return bool(re.search(
        r"\bwhat\s+(?:are|is)\s+(?:econz(?:'s)?|our|the)\s+(?:ai\s+|genai\s+|all\s+)?capabilit"
        r"|\bwhat\s+(?:\w+\s+)?(?:capabilities|features|solutions?)\s+does\s+(?:econz|we)\s+(?:have|offer)\b"
        r"|\bwhat\s+(?:capabilities|features|solutions?)\s+(?:\w+\s+)?does\s+(?:econz|we)\b"
        r"|\bwhat\s+(?:does|do)\s+(?:fin|cld|ai|gw)-\d+"
        r"|\b(?:explain|tell\s+me\s+about)\b",
        text,
    ))



def _extract_target_domain(text: str) -> str | None:
    """

    Extract the target industry/domain from the query text.
    Returns the domain as a normalized lowercase string, or None.
    """
    domain_map = [
        # ── Non-library domains checked FIRST to avoid partial keyword false-positives ──
        # (e.g. "ai" inside "airport", "logistics" partial match with "logic")
        (["airport", "aviation", "airline", "flight", "runway", "baggage", "terminal",
          "ground handling", "atc"], "aviation"),
        (["hospital", "healthcare", "clinic", "patient", "clinical", "medical",
          "physician", "nursing", "health care"], "healthcare"),
        (["logistics", "supply chain", "warehouse", "freight", "shipping", "logistics",
          "fleet", "cargo", "last-mile", "delivery"], "logistics"),
        (["manufacturing", "factory", "plant", "assembly", "shop floor"], "manufacturing"),
        (["retail", "ecommerce", "e-commerce", "store", "merchandising"], "retail"),
        (["education", "university", "school", "edtech", "campus", "student", "faculty"], "education"),
        (["construction", "mining", "site management", "building", "contractor"], "construction"),
        (["energy", "utility", "utilities", "power grid", "renewable", "solar"], "energy"),
        (["telecom", "telecommunications", "telco", "carrier", "network operator"], "telecom"),
        (["agriculture", "farming", "agri"], "agriculture"),
        (["automotive", "vehicle", "mobility"], "automotive"),
        (["government", "public sector", "municipality", "civic"], "government"),
        # ── Library domains checked after non-library ──
        (["fintech", "finance", "financial", "payment", "bank", "banking", "neobank",
          "digital wallet", "digital payment", "lending", "remittance", "insurance",
          "fraud", "kyc", "aml", "treasury", "regtech"], "fintech"),
        (["genai", "llm", "generative ai", "machine learning", "nlp", "gemini",
          "vertex", "rag", "chatbot", "knowledge assistant", "document intelligence",
          "proposal automation", "copilot"], "ai_genai"),
        ([" ai ", "ai use", "ai and", "and ai", "ai-", "ai/"], "ai_genai"),
        (["cloud", "gcp", "google cloud", "aws", "azure", "migration", "modernization",
          "kubernetes", "serverless", "devops", "finops", "infrastructure", "legacy"], "cloud"),
        (["workspace", "gmail", "google workspace", "drive", "meet", "docs", "sheets",
          "collaboration", "productivity", "identity"], "google_workspace"),
        (["field operations", "field worker", "field service", "gps tracking",
          "workforce management", "time attendance", "dispatch"], "field_operations"),
        (["retail", "ecommerce", "e-commerce", "store", "merchandising"], "retail"),
        (["education", "university", "school", "edtech", "campus", "student", "faculty"], "education"),
        (["construction", "mining", "site management", "building", "contractor"], "construction"),
        (["energy", "utility", "utilities", "oil", "gas", "power grid", "renewable", "solar"], "energy"),
        (["telecom", "telecommunications", "telco", "carrier", "network operator"], "telecom"),
        (["agriculture", "farming", "agri"], "agriculture"),
        (["automotive", "vehicle", "mobility"], "automotive"),
        (["government", "public sector", "municipality", "civic"], "government"),
        (["field operations", "field worker", "field service", "gps tracking",
          "workforce management", "time attendance", "dispatch"], "field_operations"),
    ]

    for keywords, domain in domain_map:
        if any(kw in text for kw in keywords):
            return domain
    return None


def _extract_requested_capabilities(text: str) -> list[str]:
    """
    Extract specific capability mentions from the query text.
    """
    cap_patterns = {
        "fraud detection": [r"\bfraud\s+detection\b", r"\bfraud\s+prevention\b", r"\banti.fraud\b"],
        "KYC/AML compliance": [r"\bkyc\b", r"\baml\b", r"\bkyc.aml\b"],
        "credit risk": [r"\bcredit\s+risk\b", r"\bcredit\s+scoring\b"],
        "GPS tracking": [r"\bgps\s+tracking\b", r"\blocation\s+tracking\b", r"\breal.time\s+tracking\b"],
        "workforce management": [r"\bworkforce\s+management\b", r"\bworkforce\s+scheduling\b"],
        "RAG / knowledge assistant": [r"\b(?:rag|knowledge\s+assistant|document\s+intelligence)\b"],
        "cloud migration": [r"\bcloud\s+migration\b", r"\blegacy\s+modernization\b"],
        "Google Workspace": [r"\bgoogle\s+workspace\b", r"\bgmail\b", r"\bgoogle\s+drive\b"],
        "field dispatch": [r"\bfield\s+dispatch\b", r"\bjob\s+scheduling\b", r"\bdispatch\b"],
        "proposal automation": [r"\bproposal\s+automation\b", r"\bsales\s+research\b"],
        "document processing": [r"\bdocument\s+processing\b", r"\bdocument\s+classification\b"],
        "cost optimization": [r"\bcost\s+optim\w+\b", r"\bfinops\b"],
        "DevOps / CI/CD": [r"\bdevops\b", r"\bci.cd\b", r"\bkubernetes\b", r"\bserverless\b"],
        "meeting intelligence": [r"\bmeeting\s+intelligence\b", r"\bmeeting\s+summar\w+\b"],
    }
    found = []
    for cap_name, patterns in cap_patterns.items():
        if any(re.search(p, text) for p in patterns):
            found.append(cap_name)
    return found


# =============================================================================
# Client / Company extraction (unchanged from original)
# =============================================================================

def extract_client_info(user_request: str) -> ClientInfo:
    """Parse structured client/company hints from the user query."""
    client_name = None
    company_name = None
    company_description = None

    client_match = re.search(
        r"client\s*:\s*(.+?)(?:\s*/|\s*\n|$)",
        user_request,
        re.IGNORECASE,
    )
    if client_match:
        client_name = client_match.group(1).strip()

    company_match = re.search(
        r"company\s*:\s*([^—–\-\n/]+?)(?:\s*[—–-]+\s*(.+?))?(?:\s*/|\s*\n|$)",
        user_request,
        re.IGNORECASE,
    )
    if company_match:
        company_name = company_match.group(1).strip()
        if company_match.group(2):
            company_description = company_match.group(2).strip()

    return ClientInfo(
        client_name=client_name,
        company_name=company_name,
        company_description=company_description,
    )


def extract_company_name(user_request: str) -> str | None:
    """
    Try to extract a target company name from the request using natural-language
    patterns or basic word capitalization.
    """
    # Structured extraction first
    info = extract_client_info(user_request)
    if info.company_name:
        return info.company_name

    # NL patterns
    patterns = [
        r"(?:pitch\s+to|pitch\s+for|email\s+to|write\s+to|reach\s+out\s+to|target)\s+([A-Z][A-Za-z0-9\s&]+?)(?:\s*[—\-,.]|$)",
        r"(?:company|client|prospect|customer)\s+(?:called\s+|named\s+)?([A-Z][A-Za-z0-9\s&]+?)(?:\s*[—\-,.]|$)",
    ]
    non_company_indicators = {"monitoring", "patient", "detection", "hospital", "use case", "application", "solution"}
    for pattern in patterns:
        match = re.search(pattern, user_request)
        if match:
            name = match.group(1).strip()
            if 2 < len(name) < 50 and len(name.split()) <= 4:
                if not any(kw in name.lower() for kw in non_company_indicators):
                    return name

    # Short all-capitalised query → company name
    words = user_request.strip().split()
    if 1 <= len(words) <= 4:
        non_cap_common = {"a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "with", "of"}
        capitalized = [w for w in words if w and (w[0].isupper() or w.lower() in non_cap_common)]
        if len(capitalized) == len(words):
            return user_request.strip()

    return None
