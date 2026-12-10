"""In-process GGUF client and JSON validation for all LLM calls.

Loads a local GGUF through llama.cpp and adds schema validation with
bounded retries: responses are parsed as JSON and checked against the
expected shape before being accepted.

Grammar-constrained decoding is a fallback only; retry-based JSON
validation is the v1 approach.

The ``llama-cpp-python`` package is imported lazily, so this module can
be imported and tested without the native runtime installed.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

__all__ = [
    "LLMError",
    "LLMClient",
    "ModelPool",
    "RoleLLM",
    "strip_code_fences",
    "validate_schema",
]


class LLMError(Exception):
    """Raised when the local LLM fails or returns invalid output.

    The message includes the underlying cause (network error, HTTP status
    or JSON/schema validation problem).
    """


class _InvalidContentError(Exception):
    """Internal: the endpoint answered but with unusable content.

    Raised when a completion's ``message.content`` is null, empty,
    whitespace-only, or not a string. It carries ``status_code = 500`` so
    :meth:`LLMClient._is_retryable` retries it with exponential backoff.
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
    """In-process llama.cpp client for a local GGUF model.

    The native runtime loads lazily, so audio-only and state-inspection
    commands don't load the writing model. Pass ``client`` to inject an
    OpenAI-shaped mock in unit tests.
    """
    _CONTEXT_SAFETY_TOKENS = 512
    #: Reserve for the chat template when the prompt is counted exactly.
    _EXACT_SAFETY_TOKENS = 192
    _MAX_LENGTH_RETRIES = 2
    #: Cleared (for the process) if llama-cpp-python rejects ``response_format``.
    _json_grammar_ok = True
    #: Highest temperature a JSON retry is raised to.
    _JSON_RETRY_MAX_TEMPERATURE = 0.7

    def __init__(
        self,
        model_path: str | Path,
        *,
        client: Optional[Any] = None,
        context_size: int = 12288,
        gpu_layers: int = -1,
        flash_attn: bool = False,
        max_retries: int = 3,
        backoff_base: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model_path = Path(model_path)
        if (
            not isinstance(context_size, int)
            or isinstance(context_size, bool)
            or context_size < 1024
        ):
            raise ValueError("context_size must be an integer >= 1024")
        self.context_size = context_size
        if (
            not isinstance(gpu_layers, int)
            or isinstance(gpu_layers, bool)
            or gpu_layers < -1
        ):
            raise ValueError("gpu_layers must be -1 (all) or a non-negative integer")
        self.gpu_layers = gpu_layers
        self.flash_attn = bool(flash_attn)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._sleep = sleep
        self.client = client
        self._model = None
        #: Prose answers cut at the context limit and kept (``allow_truncated``).
        self.truncations = 0

    def _load_model(self):
        """Load the configured GGUF on demand, requiring GPU support."""
        if self.client is not None:
            return self.client
        if self._model is not None:
            return self._model
        if not self.model_path.is_file():
            raise LLMError(f"GGUF model file not found: {self.model_path}")
        try:
            # On Windows this registers PyTorch's CUDA DLL directory, which
            # the llama.cpp CUDA wheel depends on for cublas/cudart.
            import torch
        except ImportError:
            torch = None
        if (
            self.gpu_layers != 0
            and torch is not None
            and not torch.cuda.is_available()
        ):
            raise LLMError(
                "CUDA is unavailable to PyTorch. Install the CUDA-enabled "
                "PyTorch build before loading the GGUF with GPU layers."
            )
        try:
            import llama_cpp
        except ImportError as exc:
            raise LLMError(
                "llama-cpp-python is not installed. Install the CUDA-enabled "
                "build using the command in README.md (Setup)."
            ) from exc
        if self.gpu_layers != 0 and not llama_cpp.llama_supports_gpu_offload():
            raise LLMError(
                "llama-cpp-python was installed without GPU offload support. "
                "Reinstall its CUDA-enabled build; StoryAI will not silently "
                "run the GGUF on CPU."
            )
        print(
            f"Loading GGUF model: {self.model_path} "
            f"(context {self.context_size:,}, GPU layers {self.gpu_layers}"
            + (", flash attention" if self.flash_attn else "") + ")"
        )
        try:
            self._model = llama_cpp.Llama(
                model_path=str(self.model_path),
                n_ctx=self.context_size,
                n_gpu_layers=self.gpu_layers,
                flash_attn=self.flash_attn,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001 - native runtime errors vary
            raise LLMError(f"Could not load GGUF model {self.model_path}: {exc}") from exc
        return self._model

    _warned_unsupported: set = set()

    @classmethod
    def _supported_sampling(cls, model: Any, sampling: Dict[str, float]) -> Dict[str, float]:
        """Drop sampling keys the installed llama-cpp-python does not accept.

        ``min_p`` and ``repeat_penalty`` are long supported; newer samplers
        such as DRY depend on the version. Unsupported keys are dropped with
        a one-time warning instead of failing the call.
        """
        optional = {"dry_multiplier"}
        if not optional & set(sampling):
            return sampling
        try:
            params = inspect.signature(model.create_chat_completion).parameters
            accepts_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            return {k: v for k, v in sampling.items() if k not in optional}
        kept = {}
        for key, value in sampling.items():
            if key in optional and key not in params and not accepts_any:
                if key not in cls._warned_unsupported:
                    cls._warned_unsupported.add(key)
                    print(
                        f"warning: this llama-cpp-python does not support {key}; "
                        "it is ignored (update llama-cpp-python to use it)"
                    )
                continue
            kept[key] = value
        return kept

    def close(self) -> None:
        """Release the model and its GPU allocations so Qwen3-TTS can run."""
        model, self._model = self._model, None
        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                close()
            del model
            gc.collect()

    # ------------------------------------------------------------------
    # Plain completion
    # ------------------------------------------------------------------
    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.8,
        min_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        dry_multiplier: Optional[float] = None,
        json_mode: bool = False,
        allow_truncated: bool = False,
    ) -> str:
        """Send one chat completion and return the content string.

        *json_mode* constrains the in-process model to valid JSON with
        llama.cpp's JSON grammar (``response_format``), so a JSON step cannot
        fail on malformed output; it is skipped when the installed
        llama-cpp-python does not accept it. *allow_truncated* returns the
        text cut at its last complete sentence when the output reaches the
        token limit and the context has no room left to grow it, instead of
        raising: used for prose, where a slightly short scene beats a stopped
        run.

        *min_p* and *repeat_penalty* are optional llama.cpp sampling
        controls; when ``None`` they are not sent, so the runtime's own
        defaults apply. *dry_multiplier* turns on llama.cpp's DRY
        repetition sampler; it is sent only when the installed
        llama-cpp-python accepts it (otherwise a one-time warning). Retries with exponential backoff on transient
        5xx-like runtime errors; other failures raise :class:`LLMError`
        immediately.
        """
        sampling: Dict[str, float] = {}
        if min_p is not None:
            sampling["min_p"] = min_p
        if repeat_penalty is not None:
            sampling["repeat_penalty"] = repeat_penalty
        if dry_multiplier:
            sampling["dry_multiplier"] = dry_multiplier
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        available_tokens = self._available_output_tokens(messages)
        max_allowed = available_tokens
        if max_allowed < 64:
            raise LLMError(
                "The prompt leaves too little room for a response in the configured "
                f"{self.context_size:,}-token context. Shorten or split this request, "
                "or increase llm_context_size to match the model's supported context."
            )
        request_tokens = min(max_tokens, max_allowed)

        for length_attempt in range(self._MAX_LENGTH_RETRIES + 1):
            last_error: Optional[BaseException] = None
            choice = None
            content = None
            for attempt in range(self.max_retries):
                try:
                    model = self._load_model()
                    if self.client is not None:
                        extra = {"extra_body": dict(sampling)} if sampling else {}
                        response = model.chat.completions.create(
                            model="local",
                            messages=messages,
                            max_tokens=request_tokens,
                            temperature=temperature,
                            **extra,
                        )
                    else:
                        extra_args = dict(self._supported_sampling(model, sampling))
                        if json_mode and self._json_grammar_ok:
                            extra_args["response_format"] = {"type": "json_object"}
                        try:
                            response = model.create_chat_completion(
                                messages=messages,
                                max_tokens=request_tokens,
                                temperature=temperature,
                                **extra_args,
                            )
                        except TypeError:
                            if "response_format" not in extra_args:
                                raise
                            # Older llama-cpp-python: no JSON grammar; retries
                            # with validation feedback still apply.
                            type(self)._json_grammar_ok = False
                            extra_args.pop("response_format")
                            response = model.create_chat_completion(
                                messages=messages,
                                max_tokens=request_tokens,
                                temperature=temperature,
                                **extra_args,
                            )
                    choice = (
                        response["choices"][0]
                        if isinstance(response, dict)
                        else response.choices[0]
                    )
                    message = (
                        choice.get("message", {})
                        if isinstance(choice, dict)
                        else choice.message
                    )
                    content = (
                        message.get("content")
                        if isinstance(message, dict)
                        else message.content
                    )
                    if not isinstance(content, str) or not content.strip():
                        raise _InvalidContentError(
                            f"LLM returned unusable content "
                            f"({type(content).__name__}: {content!r})"
                        )
                    break
                except Exception as exc:  # noqa: BLE001 - classified below
                    if self._is_retryable(exc):
                        last_error = exc
                        choice = None
                        content = None
                        if attempt < self.max_retries - 1:
                            self._sleep(self.backoff_base * (2 ** attempt))
                            continue
                        break
                    raise LLMError(f"LLM request failed: {exc}") from exc
            if choice is None:
                raise LLMError(
                    f"LLM request failed after {self.max_retries} attempt(s): "
                    f"{last_error}"
                ) from last_error

            finish_reason = (
                choice.get("finish_reason")
                if isinstance(choice, dict)
                else getattr(choice, "finish_reason", None)
            )
            if finish_reason in {"length", "max_tokens"}:
                if (
                    length_attempt < self._MAX_LENGTH_RETRIES
                    and request_tokens < max_allowed
                ):
                    request_tokens = min(
                        max_allowed, max(request_tokens * 2, request_tokens + 512)
                    )
                    continue
                if allow_truncated:
                    kept = _cut_to_last_sentence(content)
                    if kept:
                        self.truncations += 1
                        return kept
                raise LLMError(
                    "LLM output was cut off at its token limit "
                    f"({request_tokens:,} tokens). The request used about "
                    f"{self.context_size - available_tokens:,} context tokens and "
                    f"cannot grow further within the configured {self.context_size:,}-token "
                    "context. Shorten or split this step, or increase "
                    "llm_context_size if the model supports a larger context."
                )
            return content

        raise LLMError("LLM output remained truncated after automatic retries")

    def count_tokens(self, text: str) -> Optional[int]:
        """Exact token count from the loaded model's tokenizer, else ``None``.

        Only the in-process llama.cpp model has a tokenizer; an injected test
        client does not, and then callers fall back to an estimate.
        """
        if self.client is not None:
            return None
        try:
            model = self._load_model()
            return len(model.tokenize(text.encode("utf-8"), add_bos=False, special=True))
        except LLMError:
            raise
        except Exception:  # noqa: BLE001 - tokenizer API differences: estimate instead
            return None

    def available_output_tokens(self, prompt: str, system: Optional[str] = None) -> int:
        """Tokens left for the answer to *prompt* in the configured context."""
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self._available_output_tokens(messages)

    def _available_output_tokens(self, messages: List[Dict[str, str]]) -> int:
        """Remaining context space for generated text.

        With the in-process model the prompt is counted exactly with its own
        tokenizer, plus a small reserve for the chat template. Otherwise one
        token per three UTF-8 bytes is assumed, which errs on the safe side
        for prose and JSON, with a larger fixed reserve.
        """
        exact = [self.count_tokens(m.get("content", "")) for m in messages]
        if exact and all(n is not None for n in exact):
            used = sum(exact) + 16 * len(messages)  # type: ignore[arg-type]
            return max(0, self.context_size - used - self._EXACT_SAFETY_TOKENS)
        prompt_bytes = sum(
            len(message.get("content", "").encode("utf-8"))
            for message in messages
        )
        message_overhead = 32 * len(messages)
        prompt_estimate = math.ceil(prompt_bytes / 3) + message_overhead
        return max(
            0,
            self.context_size - prompt_estimate - self._CONTEXT_SAFETY_TOKENS,
        )

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        """Retry server/transient errors, but fail fast on local load errors."""
        if isinstance(exc, LLMError):
            return False
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            return status >= 500
        return False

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
        min_p: Optional[float] = None,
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
        current_max_tokens = max_tokens

        for attempt in range(self.max_retries):
            # A retry at the same low temperature tends to repeat the same
            # mistake: warm each retry up a little.
            attempt_temperature = (
                temperature
                if attempt == 0
                else min(
                    max(temperature, self._JSON_RETRY_MAX_TEMPERATURE),
                    temperature + 0.2 * attempt,
                )
            )
            raw = self.complete(
                current_prompt,
                system=system,
                max_tokens=current_max_tokens,
                temperature=attempt_temperature,
                min_p=min_p,
                json_mode=True,
            )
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
                    # Invalid JSON often means the model hit its output ceiling.
                    # Raise the next attempt's budget; complete() still clamps it
                    # to the configured context window.
                    current_max_tokens = min(
                        self.context_size,
                        max(current_max_tokens * 2, current_max_tokens + 512),
                    )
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


_SENTENCE_END = re.compile(r"""[.!?]["')\]]*(?=\s|$)""")


def _cut_to_last_sentence(text: Optional[str]) -> str:
    """*text* up to its last complete sentence ('' if there is none)."""
    if not isinstance(text, str):
        return ""
    ends = list(_SENTENCE_END.finditer(text))
    if not ends:
        return ""
    return text[: ends[-1].end()].strip()


class ModelPool:
    """Several GGUF models that take turns on one GPU.

    A writer and a reviewer model do not both fit in 16 GB, so only the
    model in use is loaded: asking for another role closes the current one
    first (its GPU memory is released) and the next call loads the new one.
    The pipeline groups each role's calls (a chapter's drafts, then all its
    reviews, then the revisions) so a chapter needs only a few switches.
    """

    def __init__(self, clients: Dict[str, "LLMClient"]) -> None:
        self.clients = dict(clients)
        self.active: Optional[str] = None
        #: Times the loaded model changed (the first load is not counted).
        self.switches = 0

    def use(self, role: str) -> "LLMClient":
        if role != self.active:
            for name, client in self.clients.items():
                if name != role:
                    client.close()
            if self.active is not None:
                self.switches += 1
            self.active = role
        return self.clients[role]

    def close(self) -> None:
        for client in self.clients.values():
            client.close()
        self.active = None


class RoleLLM:
    """One role (``writer`` or ``reviewer``) of a :class:`ModelPool`, with the
    :class:`LLMClient` interface the pipeline uses."""

    def __init__(self, pool: ModelPool, role: str) -> None:
        self.pool = pool
        self.role = role

    @property
    def truncations(self) -> int:
        return self.pool.clients[self.role].truncations

    @property
    def context_size(self) -> int:
        return self.pool.clients[self.role].context_size

    def complete(self, *args: Any, **kwargs: Any) -> str:
        return self.pool.use(self.role).complete(*args, **kwargs)

    def complete_json(self, *args: Any, **kwargs: Any) -> Any:
        return self.pool.use(self.role).complete_json(*args, **kwargs)

    def count_tokens(self, text: str) -> Optional[int]:
        return self.pool.use(self.role).count_tokens(text)

    def available_output_tokens(self, prompt: str, system: Optional[str] = None) -> int:
        return self.pool.use(self.role).available_output_tokens(prompt, system)

    def close(self) -> None:
        """Release every model of the pool (before the audio phase)."""
        self.pool.close()
