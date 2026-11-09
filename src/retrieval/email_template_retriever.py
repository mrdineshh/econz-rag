"""
src/retrieval/email_template_retriever.py

Specialized retriever for Industry Email Templates (Template A, B, C, D).

Implements the 3-Tier Strategy:
  - Case 1: Industry email-templates chunk exists (Exact match → returns Template A/B/C/D).
  - Case 2: Email template missing for that vertical → Fallback to industry call-pitch-script / one-pager.
  - Case 3: Completely novel / custom vertical → Returns None to trigger dynamic grounded synthesis.
"""

import json
import os
from pathlib import Path
from typing import Optional, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "ingestion" / "chunk_manifest.json"

# Canonical manifest industries
CANONICAL_INDUSTRIES = [
    "BFSI",
    "Healthcare",
    "Retail & E-commerce",
    "Manufacturing",
    "Pharmaceuticals & Life Sciences",
    "Digital Native",
    "IT/ITES",
    "NBFC",
]

# Industry name normalization map (normalized keys -> canonical industry)
INDUSTRY_NORMALIZATION = {
    # BFSI
    "bfsi": "BFSI",
    "banking": "BFSI",
    "retail_banking": "BFSI",
    "retailbanking": "BFSI",
    "fintech": "BFSI",
    "fintech_startup": "BFSI",
    "insurance": "BFSI",
    "insurtech": "BFSI",
    "wealth": "BFSI",
    "wealth_management": "BFSI",

    # Healthcare
    "healthcare": "Healthcare",
    "health": "Healthcare",
    "hospital": "Healthcare",
    "hospitals": "Healthcare",
    "medical": "Healthcare",

    # Pharmaceuticals & Life Sciences
    "pharmaceuticals & life sciences": "Pharmaceuticals & Life Sciences",
    "pharmaceuticals_&_life_sciences": "Pharmaceuticals & Life Sciences",
    "pharmaceuticals_life_sciences": "Pharmaceuticals & Life Sciences",
    "pharmaceuticalslifesciences": "Pharmaceuticals & Life Sciences",
    "pharmaceuticals": "Pharmaceuticals & Life Sciences",
    "pharma": "Pharmaceuticals & Life Sciences",
    "life_sciences": "Pharmaceuticals & Life Sciences",
    "lifesciences": "Pharmaceuticals & Life Sciences",
    "biotech": "Pharmaceuticals & Life Sciences",

    # Retail & E-commerce
    "retail & e-commerce": "Retail & E-commerce",
    "retail_&_ecommerce": "Retail & E-commerce",
    "retail_&_e_commerce": "Retail & E-commerce",
    "retail_ecommerce": "Retail & E-commerce",
    "retail_e_commerce": "Retail & E-commerce",
    "retailecommerce": "Retail & E-commerce",
    "retail": "Retail & E-commerce",
    "ecommerce": "Retail & E-commerce",
    "e_commerce": "Retail & E-commerce",
    "d2c": "Retail & E-commerce",
    "fmcg": "Retail & E-commerce",

    # Manufacturing
    "manufacturing": "Manufacturing",
    "industrial": "Manufacturing",
    "automotive": "Manufacturing",
    "supply_chain": "Manufacturing",
    "supplychain": "Manufacturing",

    # Digital Native
    "digital native": "Digital Native",
    "digital_native": "Digital Native",
    "digitalnative": "Digital Native",
    "saas": "Digital Native",
    "startup": "Digital Native",
    "startups": "Digital Native",
    "tech": "Digital Native",

    # IT/ITES
    "it/ites": "IT/ITES",
    "it_ites": "IT/ITES",
    "itites": "IT/ITES",
    "it": "IT/ITES",
    "ites": "IT/ITES",
    "tech_services": "IT/ITES",
    "software_services": "IT/ITES",

    # NBFC
    "nbfc": "NBFC",
    "nbfcs": "NBFC",
    "microfinance": "NBFC",
    "mfi": "NBFC",
    "lending": "NBFC",
}

# Template variant normalization
TEMPLATE_VARIANTS = {
    "TEMPLATE_A": ["template_a", "template a", "cold outreach", "prospecting", "cold email", "first touch"],
    "TEMPLATE_B": ["template_b", "template b", "follow up", "follow-up", "post-demo", "discovery call", "next steps"],
    "TEMPLATE_C": ["template_c", "template c", "event", "webinar", "re-engagement", "nudge", "invite"],
    "TEMPLATE_D": ["template_d", "template d", "executive", "nurture", "c-suite", "leadership", "vp", "director"],
}


def normalize_industry(industry: str | None) -> Optional[str]:
    """Normalize industry string to canonical knowledge-base key."""
    if not industry:
        return None
    raw = industry.strip()
    # 1. Exact match against canonical list
    for c_ind in CANONICAL_INDUSTRIES:
        if raw.lower() == c_ind.lower():
            return c_ind

    # 2. Keyed lookup
    cleaned = raw.lower().replace("-", "_").replace(" ", "_")
    if cleaned in INDUSTRY_NORMALIZATION:
        return INDUSTRY_NORMALIZATION[cleaned]

    # 3. Strip all non-alphanumeric
    alphanumeric = "".join(ch for ch in raw.lower() if ch.isalnum())
    if alphanumeric in INDUSTRY_NORMALIZATION:
        return INDUSTRY_NORMALIZATION[alphanumeric]

    # 4. Partial substring match
    for k, v in INDUSTRY_NORMALIZATION.items():
        if k in cleaned or cleaned in k:
            return v

    return None


def classify_template_variant(text: str) -> str:
    """Classify user query into Template A, B, C, or D."""
    t_lower = text.lower()
    
    # Check for Follow-up (Template B)
    if any(k in t_lower for k in ["follow up", "follow-up", "after call", "after demo", "recap", "post call"]):
        return "TEMPLATE_B"
    
    # Check for Event / Webinar / Re-engagement (Template C)
    if any(k in t_lower for k in ["webinar", "event", "re-engage", "reengagement", "nudge", "invite", "long time"]):
        return "TEMPLATE_C"
    
    # Check for Executive Nurture (Template D)
    if any(k in t_lower for k in ["executive", "nurture", "c-suite", "cxo", "cio", "cto", "ciso", "vp", "board", "leadership"]):
        return "TEMPLATE_D"
    
    # Default: Cold Outreach / Prospecting (Template A)
    return "TEMPLATE_A"


_CACHED_MANIFEST: Optional[list[dict]] = None


def _load_manifest_chunks() -> list[dict]:
    """Load chunks from manifest or local cache."""
    global _CACHED_MANIFEST
    if _CACHED_MANIFEST is not None:
        return _CACHED_MANIFEST
    
    chunks = []
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                chunks = data.get("chunks", [])
                _CACHED_MANIFEST = chunks
        except Exception as e:
            print(f"[email_template_retriever] Failed to load manifest: {e}")
    return chunks


def retrieve_email_template(
    industry: str | None,
    template_variant: str = "TEMPLATE_A",
) -> Optional[Dict[str, Any]]:
    """
    Retrieve the industry-specific email template chunk according to the 3-Tier Strategy:
      - Tier 1: Exact industry email-templates chunk matching template variant (A, B, C, D).
      - Tier 2: Industry call-pitch-script or one-pager fallback when email-templates is missing.
      - Tier 3: Novel/unmatched industry → returns None to trigger dynamic grounded generation.
    """
    norm_industry = normalize_industry(industry)
    chunks = _load_manifest_chunks()
    if not chunks:
        return None

    if norm_industry:
        # Tier 1: Look for exact email-templates chunk matching industry and template variant
        variant_keywords = TEMPLATE_VARIANTS.get(template_variant, TEMPLATE_VARIANTS["TEMPLATE_A"])
        
        for c in chunks:
            c_ind = c.get("industry")
            c_type = c.get("doc_type")
            if c_ind == norm_industry and c_type == "email-templates":
                c_text = (c.get("text") or c.get("content") or "").lower()
                c_id = c.get("chunk_id", "").lower()
                
                # Match template variant (e.g., 'template_a', 'cold_outreach')
                if any(k.replace(" ", "_") in c_id for k in variant_keywords) or any(k in c_text for k in variant_keywords):
                    return {
                        "source": "exact_email_template",
                        "tier": 1,
                        "industry": norm_industry,
                        "doc_type": "email-templates",
                        "template_variant": template_variant,
                        "chunk_id": c.get("chunk_id"),
                        "template_name": f"{norm_industry} Email Template ({template_variant})",
                        "title": f"{norm_industry} Email Template ({template_variant})",
                        "text": c.get("text") or c.get("content", ""),
                    }

        # Tier 1 fallback: If variant not strictly matched, return any email-template chunk for that industry
        for c in chunks:
            if c.get("industry") == norm_industry and c.get("doc_type") == "email-templates":
                return {
                    "source": "general_industry_email_template",
                    "tier": 1,
                    "industry": norm_industry,
                    "doc_type": "email-templates",
                    "template_variant": template_variant,
                    "chunk_id": c.get("chunk_id"),
                    "template_name": f"{norm_industry} Email Template (General)",
                    "title": f"{norm_industry} Email Template",
                    "text": c.get("text") or c.get("content", ""),
                }

        # Tier 2: Fallback to industry's call-pitch-script or one-pager if email-templates chunk missing
        for c in chunks:
            if c.get("industry") == norm_industry and c.get("doc_type") in ("call-pitch-script", "one-pager"):
                return {
                    "source": "industry_pitch_fallback",
                    "tier": 2,
                    "industry": norm_industry,
                    "doc_type": c.get("doc_type"),
                    "template_variant": template_variant,
                    "chunk_id": c.get("chunk_id"),
                    "template_name": f"{norm_industry} Sales Pitch Reference ({c.get('doc_type')})",
                    "title": f"{norm_industry} Sales Pitch Reference ({c.get('doc_type')})",
                    "text": c.get("text") or c.get("content", ""),
                }

    # Tier 3: Novel / unknown industry -> return None to trigger dynamic grounded generation
    return None

