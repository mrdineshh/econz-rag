"""
src/ingestion/crawler/extractor.py

Sends cleaned page text to Gemini gemini-2.5-flash with the project's
fixed JSON extraction schema.

Returns the extracted dict. Fields are null/empty rather than guessed
— this feeds the grounding pipeline, so gaps beat hallucinations.
"""

import os
import json
from pydantic import BaseModel
from typing import Optional


class ExtractedCompanyInfo(BaseModel):
    company_name: Optional[str] = None
    industry: Optional[str] = None
    company_size: Optional[str] = None
    hq_location: Optional[str] = None
    products_or_services: list[str] = []
    recent_news_or_milestones: list[str] = []
    leadership_names: list[str] = []
    tech_stack_mentions: list[str] = []


_SYSTEM_PROMPT = """You are a precise data extraction assistant.
Extract factual information from the given web page text into the specified JSON schema.

RULES:
- Only extract information explicitly stated in the text.
- Leave fields null or empty list if the information is not clearly present.
- Do NOT guess, infer, or hallucinate. A null is always better than a guess.
- For lists, include only items explicitly mentioned.
- company_size: extract headcount or size category if mentioned (e.g. "200 employees", "SMB").
- tech_stack_mentions: only include technology names explicitly mentioned.
"""


def extract_structured_info(
    raw_text: str,
    page_type: str,
    source_url: str,
) -> dict:
    """
    Call Gemini to extract structured fields from clean page text.
    Returns the extracted dict (all fields present, some may be null/[]).
    Returns empty extracted dict if Gemini call fails.
    """
    if not raw_text or len(raw_text.strip()) < 50:
        return ExtractedCompanyInfo().model_dump()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set")

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        # Truncate to ~4000 chars to stay within token budget
        text_snippet = raw_text[:4000]

        prompt = (
            f"Page type: {page_type}\n"
            f"Source URL: {source_url}\n\n"
            f"Page text:\n{text_snippet}"
        )

        import os as _os
        response = client.models.generate_content(
            model=_os.environ.get("GEMINI_GENERATION_MODEL", "gemini-2.5-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=ExtractedCompanyInfo,
            ),
        )

        extracted = json.loads(response.text)
        # Ensure all schema fields are present
        result = ExtractedCompanyInfo(**extracted)
        return result.model_dump()

    except Exception as e:
        print(f"  [extractor] Gemini extraction failed for {source_url}: {e}")
        return ExtractedCompanyInfo().model_dump()
