"""Google Gemini LLM service with prompt-injection defenses and structured JSON support."""

from functools import lru_cache
import json
import re
import time
from typing import Any, Optional

from google import genai
from google.genai import types

from backend.core.config import get_settings
from backend.core.logging import get_logger

logger = get_logger("services.llm")


class LLMServiceError(Exception):
    """Raised when Gemini LLM generation fails or is misconfigured."""


@lru_cache(maxsize=2)
def _cached_llm_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _get_client() -> genai.Client:
    settings = get_settings()
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise LLMServiceError(
            "GEMINI_API_KEY is not configured. Please set a valid Gemini API key."
        )
    return _cached_llm_client(settings.gemini_api_key)


def _is_transient_gemini_error(exc: Exception) -> tuple[bool, str]:
    """Identify transient Gemini API errors (429, 503, 502, 504, 500) safe to retry."""
    msg = str(exc)
    upper = msg.upper()
    if "429" in msg or "RESOURCE_EXHAUSTED" in upper:
        return True, "429 RESOURCE_EXHAUSTED"
    if "503" in msg or "UNAVAILABLE" in upper:
        return True, "503 UNAVAILABLE"
    if any(code in msg for code in ("500", "502", "504")) or "DEADLINE_EXCEEDED" in upper:
        return True, "TRANSIENT_SERVER_ERROR"
    return False, ""


def _parse_retry_delay(exc: Exception, default_delay: float, cap: float = 65.0) -> float:
    """Extract Retry-After or 'retry in Xs' from exception message/response if present."""
    msg = str(exc)
    match = re.search(r"(?:retry[- ]after[:\s]+|retry in )(\d+(?:\.\d+)?)\s*s?", msg, re.IGNORECASE)
    if match:
        return min(max(float(match.group(1)) + 1.0, 0.5), cap)
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        ra = resp.headers.get("Retry-After")
        if ra:
            try:
                return min(max(float(ra), 0.5), cap)
            except ValueError:
                pass
    return min(default_delay, cap)


def _call_with_retry(fn, max_retries: Optional[int] = None, base_delay: Optional[float] = None):
    """Execute a Gemini API call with bounded exponential backoff on 429 and 503/transient errors."""
    settings = get_settings()
    retries = settings.llm_max_retries if max_retries is None else max_retries
    base = settings.llm_retry_base_delay if base_delay is None else base_delay

    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:
            is_transient, label = _is_transient_gemini_error(exc)
            if is_transient and attempt < retries:
                if "429" in label:
                    default_wait = max(20.0 * (attempt + 1), base * (2 ** attempt))
                    delay = _parse_retry_delay(exc, default_wait, cap=65.0)
                else:
                    default_wait = base * (2 ** attempt)
                    delay = _parse_retry_delay(exc, default_wait, cap=30.0)
                logger.warning(
                    "Gemini transient error (%s); retrying attempt %d/%d in %.1fs",
                    label,
                    attempt + 1,
                    retries,
                    delay,
                )
                time.sleep(delay)
                continue
            raise


def generate_text(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    model_name: Optional[str] = None,
) -> str:
    """Generate a text response from Gemini."""
    settings = get_settings()
    client = _get_client()
    target_model = model_name or settings.gemini_model

    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
    )

    try:
        response = _call_with_retry(
            lambda: client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=config,
            )
        )
        text = getattr(response, "text", None)
        if not text:
            raise LLMServiceError("Gemini returned an empty response.")
        return text.strip()
    except LLMServiceError:
        raise
    except Exception as exc:
        logger.error("Gemini LLM call failed: %s", exc)
        raise LLMServiceError(f"Gemini API request failed: {exc}") from exc


def generate_json(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.1,
) -> dict[str, Any]:
    """Generate and parse a JSON object response from Gemini."""
    settings = get_settings()
    client = _get_client()

    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
        response_mime_type="application/json",
    )

    try:
        response = _call_with_retry(
            lambda: client.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
                config=config,
            )
        )
        raw = getattr(response, "text", None)
        if not raw:
            raise LLMServiceError("Gemini returned an empty JSON response.")
        cleaned = raw.strip()
        # Strip markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse JSON from Gemini: %s", exc)
        raise LLMServiceError("AI service returned malformed JSON output.") from exc
    except LLMServiceError:
        raise
    except Exception as exc:
        logger.error("Gemini JSON LLM call failed: %s", exc)
        raise LLMServiceError(f"Gemini API request failed: {exc}") from exc
