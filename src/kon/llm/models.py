"""Model metadata discovered from an OpenAI-compatible endpoint.

Kon has no built-in provider catalog: models are learned from the
endpoint's ``/models`` listing (see :mod:`kon.llm.discovery`) and are
described solely by the model id, the base URL they were discovered
from, and whatever capabilities the endpoint reported.
"""

from dataclasses import dataclass

DEFAULT_MAX_TOKENS = 16384


@dataclass
class Model:
    id: str  # Model ID as reported by the endpoint (e.g., "gpt-4o-mini")
    base_url: str  # API endpoint the model was discovered from
    max_tokens: int  # Max output tokens
    supports_images: bool  # Native vision support
    supports_thinking: bool  # Reasoning/thinking support
    context_window: int | None = None  # Max context (None = use config default)
    vision_model: str | None = None  # Fallback vision model if no native support
