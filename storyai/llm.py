"""LLM client: one helper for every JSON-producing call.

Wraps an OpenAI-compatible ``/v1/chat/completions`` endpoint (KoboldCpp)
and adds schema validation with bounded retries: the response is parsed
as JSON and checked against the expected shape, and on failure the call
is retried up to a fixed number of times before raising.

Grammar-constrained decoding is a fallback only; retry-based JSON
validation is the v1 approach.

The ``openai`` package is imported lazily (only when a real client is
constructed without an injected one), so this module can be imported
and tested without the package installed.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Union

__all__ = [
    "LLMError",
    "LLMClient",
    "strip_code_fences",
    "validate_schema",
]


class LLMError(Exception):
    """Raised when the LLM endpoint fails after all retries are exhausted.

    The message includes the underlying cause (network error, HTTP status
    or JSON/schema validation problem).
    """


class _InvalidContentError(Exception):
    """Internal: the endpoint answered but with unusable content.

    Raised when a completion's ``message.content`` is null, empty,
    whitespace-only, or not a string. It carries ``status_code = 500`` so
    :meth:`LLMClient._is_retryable` classifies it as a server-side failure
    (exponential-backoff retry) whether or not the ``openai`` package is
    installed.
    """

    status_code = 500


def strip_code_fences(text: str) -> str:
    """Return *text* without surrounding markdown code fences.

    Handles both ```` ```json ... ``` ```` and bare ```` ``` ... ``` ````
    wrappers. Text without fences is returned unchanged (stripped).
    """
    text = text.strip()
    match = re.match(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```\s*$", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def validate_schema(obj: Any, spec: Dict[str, Any]) -> None:
    """Hand-rolled schema check for JSON objects.

    *spec* is a mapping of key name to a constraint dict:

    - ``"type"``: required Python type (or tuple of types) the value must
      satisfy;
    - ``"required"``: bool, default ``True`` — if the key is missing and
      required is true, raise;
    - ``"min_length"`` / ``"max_length"``: for lists (and strings), the
      allowed length bounds.

    Raises :class:`ValueError` with a human-readable reason on the first
    violation. Returns ``None`` when the object passes, so it can be used
    directly as a ``schema_validator`` callable::

        client.complete_json(prompt, schema_validator=lambda o: validate_schema(o, SPEC))
    """
    if not isinstance(obj, dict):
        raise ValueError(f"expected a JSON object, got {type(obj).__name__}")
    for key, constraints in spec.items():
        present = key in obj
        required = constraints.get("required", True)
        if not present:
            if required:
                raise ValueError(f"missing required key: {key!r}")
            continue
        value = obj[key]
        expected = constraints.get("type")
        if expected is not None and not isinstance(value, expected):
            names = expected if isinstance(expected, tuple) else (expected,)
            raise ValueError(
                f"key {key!r} must be of type "
                f"{'/'.join(t.__name__ for t in names)}, "
                f"got {type(value).__name__}"
            )
        if isinstance(value, (list, str)):
            min_len = constraints.get("min_length")
            max_len = constraints.get("max_length")
            if min_len is not None and len(value) < min_len:
                raise ValueError(
                    f"key {key!r} must have at least {min_len} item(s), "
                    f"got {len(value)}"
                )
            if max_len is not None and len(value) > max_len:
                raise ValueError(
                    f"key {key!r} must have at most {max_len} item(s), "
                    f"got {len(value)}"
                )
    return None


class LLMClient:
    """OpenAI-compatible chat client pointed at a local LLM (KoboldCpp).

    ``llm_url`` should be the OpenAI-compatible root, e.g.
    ``http://localhost:5001/v1``. It is passed straight through as the
    SDK's ``base_url`` (trailing slash stripped); the SDK appends
    ``/chat/completions`` itself.

    Pass ``client=<mock or real OpenAI client>`` to inject a client
    (used by tests so the ``openai`` package is not required).
    """

    #: Model name sent to the endpoint; KoboldCpp serves whatever is loaded.
    MODEL = "local"

    def __init__(
        self,
        llm_url: str,
        *,
        client: Optional[Any] = None,
        max_retries: int = 3,
        backoff_base: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = llm_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._sleep = sleep
        if client is None:
            import openai  # lazy: not needed when a client is injected

            client = openai.OpenAI(base_url=self.base_url)
        self.client = client

    # ------------------------------------------------------------------
    # Plain completion
    # ------------------------------------------------------------------
    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.8,
    ) -> str:
        """Send one chat completion and return the content string.

        Retries with exponential backoff on network errors and 5xx
        responses; any other API error raises :class:`LLMError`
        immediately.
        """
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        last_error: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.MODEL,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    # Null/empty/whitespace-only/non-str content is a
                    # server-side failure: route it through the same
                    # exponential-backoff retry path as 5xx responses.
                    raise _InvalidContentError(
                        f"LLM returned unusable content "
                        f"({type(content).__name__}: {content!r})"
                    )
                return content
            except Exception as exc:  # noqa: BLE001 - classified below
                if self._is_retryable(exc):
                    last_error = exc
                    if attempt < self.max_retries - 1:
                        self._sleep(self.backoff_base * (2 ** attempt))
                        continue
                    break
                raise LLMError(f"LLM request failed: {exc}") from exc
        raise LLMError(
            f"LLM request failed after {self.max_retries} attempt(s): "
            f"{last_error}"
        ) from last_error

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        """True for network errors and 5xx API errors.

        Duck-typed first (so it works with or without the ``openai``
        package installed): any exception carrying an integer
        ``status_code`` is an HTTP API error — retry only on 5xx.
        Exceptions without a status code are treated as
        connection/network errors (``openai.APIConnectionError`` carries
        none) and are retried.
        """
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status >= 500
        try:
            import openai
        except ImportError:
            return True
        return isinstance(exc, openai.APIConnectionError)

    # ------------------------------------------------------------------
    # JSON completion with validation retries
    # ------------------------------------------------------------------
    def complete_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        schema_validator: Optional[Callable[[Any], None]] = None,
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> Any:
        """Ask the model for a JSON object and return the parsed result.

        The prompt is wrapped with strict "JSON only" instructions. The
        response has markdown code fences stripped, is parsed with
        ``json.loads`` and, if given, checked with *schema_validator*
        (a callable that raises :class:`ValueError` on invalid input).
        On any failure the error message is fed back into the next prompt
        and the call is retried; after ``max_retries`` attempts an
        :class:`LLMError` is raised with the last error.
        """
        base_prompt = (
            "Respond with ONLY a valid JSON object. No prose, no "
            "explanations, no markdown, no code fences.\n\n"
            + prompt
        )
        current_prompt = base_prompt
        last_error: Optional[str] = None

        for attempt in range(self.max_retries):
            raw = self.complete(current_prompt, system=system,
                                max_tokens=max_tokens, temperature=temperature)
            try:
                if not isinstance(raw, str):
                    # Defensive: complete() already rejects non-str
                    # content, but never let a non-str raw escape as an
                    # AttributeError — treat it as invalid JSON so the
                    # retry-with-feedback path handles it.
                    raise ValueError(
                        f"expected a string response, "
                        f"got {type(raw).__name__}"
                    )
                payload = strip_code_fences(raw)
                obj = json.loads(payload)
                if schema_validator is not None:
                    schema_validator(obj)
                return obj
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc)
                if attempt < self.max_retries - 1:
                    current_prompt = (
                        base_prompt
                        + "\n\nYour previous response was invalid: "
                        + last_error
                        + "\nRespond with valid JSON only."
                    )
                    continue
        raise LLMError(
            f"LLM did not return valid JSON after {self.max_retries} "
            f"attempt(s); last error: {last_error}"
        )
