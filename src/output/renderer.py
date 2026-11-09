"""
src/output/renderer.py

Single public function: render()
Calls pptx_builder and/or email_builder based on the requested format.

build_pptx() now returns (Path, gcs_uri).
build_eml()  now returns the .eml string (not a file path).
"""

from pathlib import Path
from dataclasses import dataclass, field

from src.output.pptx_builder import build_pptx
from src.output.email_builder import build_eml, build_email_html


@dataclass
class RenderResult:
    format:      str            # "pptx" | "email" | "both"
    pptx_path:   Path | None    # filename only (no local path)
    pptx_gcs:    str | None     # GCS URI: gs://econz-rag-assets/outputs/pptx/<name>
    eml_path:    Path | None    # None — .eml is not stored
    eml_content: str            # raw .eml string for template use
    email_html:  str            # HTML preview (always set)
    error:       str = ""


def render(
    generation_result: dict,
    format: str = "both",
    to_email: str = "",
) -> RenderResult:
    """
    Render a GenerationResult into file artifacts.

    Args:
        generation_result: The .output dict from GenerationResult.
        format:            "pptx" | "email" | "both"
        to_email:          Optional recipient email address for the .eml header.

    Returns:
        RenderResult with GCS URI for .pptx and HTML/string for email.
    """
    pptx_path   = None
    pptx_gcs    = None
    eml_path    = None
    eml_content = ""
    email_html  = ""
    error       = ""

    try:
        if format in ("pptx", "both"):
            pptx_path, pptx_gcs = build_pptx(generation_result)

        if format in ("email", "both"):
            eml_content = build_eml(generation_result, to_email=to_email)
            email_html  = build_email_html(generation_result)

    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        print(f"[renderer] Error during render: {error}")

    return RenderResult(
        format=format,
        pptx_path=pptx_path,
        pptx_gcs=pptx_gcs,
        eml_path=eml_path,
        eml_content=eml_content,
        email_html=email_html,
        error=error,
    )
