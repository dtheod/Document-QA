"""Local prompt-injection check using LLM Guard's PromptInjection scanner.

The scanner runs ProtectAI's deberta-v3-base-prompt-injection-v2 model on CPU.
It is loaded on first use and only when INJECTION_GUARD_ENABLED is true.
"""

from __future__ import annotations

import logging
import os
from typing import Literal

from app.core.config import settings

logger = logging.getLogger(__name__)

INJECTION_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
# LLM Guard's PromptInjection default; a score above this is treated as an injection
INJECTION_THRESHOLD = 0.92

SAFE = "SAFE"
INJECTION = "INJECTION"
UNAVAILABLE = "UNAVAILABLE"

QUERY_REFUSAL = (
    "Your question was blocked because it looks like a prompt "
    "injection attempt. Please rephrase it."
)
CHUNK_REFUSAL = (
    "The retrieved documents were blocked because they look like a "
    "prompt injection attempt."
)
UNAVAILABLE_REFUSAL = (
    "Your question could not be safety-checked because the prompt "
    "injection check is unavailable, so it was not processed. "
    "Please try again later."
)

SafetyLabel = Literal["SAFE", "INJECTION", "UNAVAILABLE"]

_scanners: dict[str, object] = {}


def reset_scanners() -> None:
    """Drop cached scanners. Used by tests that replace the loader."""
    _scanners.clear()


def _force_cpu() -> None:
    """Keep the classifier on CPU even if a GPU is visible."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _load_scanner(match_type: str):
    _force_cpu()
    from llm_guard.input_scanners.prompt_injection import MatchType, PromptInjection

    scanner = PromptInjection(
        threshold=INJECTION_THRESHOLD,
        match_type=MatchType(match_type),
        use_onnx=False,
    )
    pipeline = getattr(scanner, "_pipeline", None)
    if pipeline is not None:
        # transformers pipelines pick a GPU when one is present; pin this one to CPU
        if hasattr(pipeline, "model"):
            pipeline.model.to("cpu")
        pipeline.device = -1
    return scanner


def get_scanner(match_type: str = "full"):
    if match_type not in _scanners:
        _scanners[match_type] = _load_scanner(match_type)
    return _scanners[match_type]


def scan_text(text: str, *, match_type: str = "full") -> tuple[SafetyLabel, float]:
    """Classify text as SAFE or INJECTION. Fail closed if the scanner cannot run."""
    try:
        scanner = get_scanner(match_type)
        _sanitized, is_valid, risk_score = scanner.scan(text)
    except Exception as e:
        logger.error(f"Prompt injection scanner failed: {e}")
        return UNAVAILABLE, 1.0
    if is_valid:
        return SAFE, float(risk_score)
    return INJECTION, float(risk_score)


def scan_query(query: str) -> tuple[SafetyLabel, float]:
    return scan_text(query, match_type="full")


def scan_chunks(documents) -> tuple[SafetyLabel, float]:
    """Scan retrieved parent chunks. CHUNKS covers parents longer than one model window."""
    highest = -1.0
    for doc in documents or []:
        text = doc.page_content if hasattr(doc, "page_content") else str(doc)
        label, score = scan_text(text, match_type="chunks")
        if label == UNAVAILABLE:
            return UNAVAILABLE, score
        if score > highest:
            highest = score
        if label == INJECTION:
            return INJECTION, score
    return SAFE, highest


def guard_enabled() -> bool:
    return bool(settings.injection_guard_enabled)


def chunk_scan_enabled() -> bool:
    return guard_enabled() and bool(settings.injection_guard_scan_chunks)
