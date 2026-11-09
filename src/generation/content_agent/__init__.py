"""
src/generation/content_agent/__init__.py
Public surface for the Content & Deliverable Sub-Agent package.
"""
from .models import (
    DeliverableType,
    DeliverableIntent,
    DeliverableRequest,
    DeliverableResult,
    GenerationView,
    LineageView,
)
from .agent import ContentAgent, run_content_agent
from .template_resolver import TemplateResolver, ResolvedTemplate
from .context_adapter import ContextAdapter

__all__ = [
    "DeliverableType",
    "DeliverableIntent",
    "DeliverableRequest",
    "DeliverableResult",
    "GenerationView",
    "LineageView",
    "ContentAgent",
    "run_content_agent",
    "TemplateResolver",
    "ResolvedTemplate",
    "ContextAdapter",
]
