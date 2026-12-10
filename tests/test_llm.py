"""Unit tests for the in-process LLMClient and JSON validation."""

import sys
import types
from unittest.mock import Mock, patch

import pytest

from storyai.llm import LLMClient, LLMError, strip_code_fences, validate_schema


def make_client(sleeps=None):
    """Build an LLMClient around a fresh mock client.

    Returns ``(client, mock_client, sleeps)`` where *sleeps* records the
    backoff delays that would have been slept.
    """
    if sleeps is None:
        sleeps = []
    mock_client = Mock()
    client = LLMClient(
        "http://localhost:5001/v1",
        client=mock_client,
        sleep=sleeps.append,
    )
    return client, mock_client, sleeps


def response_with(content, finish_reason="stop"):
    """Mock a chat completion response with the given message content."""
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    response.choices[0].finish_reason = finish_reason
    return response


# ---------------------------------------------------------------------------
# complete()
# ---------------------------------------------------------------------------
def test_complete_returns_content_text():
    client, mock_client, _ = make_client()
    mock_client.chat.completions.create.return_value = response_with("Hello there")

    result = client.complete("Say hello", system="You are terse.")

    assert result == "Hello there"
    mock_client.chat.completions.create.assert_called_once()
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "local"
    assert kwargs["max_tokens"] == 2048
    assert kwargs["temperature"] == 0.8
    assert kwargs["messages"] == [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Say hello"},
    ]


def test_complete_retries_on_5xx_then_succeeds():
    client, mock_client, sleeps = make_client()

    class ServerError(Exception):
        status_code = 500

    mock_client.chat.completions.create.side_effect = [
        ServerError("internal server error"),
        response_with("recovered"),
    ]

    assert client.complete("ping") == "recovered"
    assert mock_client.chat.completions.create.call_count == 2
    assert sleeps == [1.0]


def test_complete_raises_llm_error_after_max_retries_on_5xx():
    client, mock_client, sleeps = make_client()

    class ServerError(Exception):
        status_code = 503

    mock_client.chat.completions.create.side_effect = ServerError("unavailable")

    with pytest.raises(LLMError) as excinfo:
        client.complete("ping")
    assert "3 attempt" in str(excinfo.value)
    assert mock_client.chat.completions.create.call_count == 3
    assert sleeps == [1.0, 2.0]


def test_complete_raises_llm_error_immediately_on_4xx():
    client, mock_client, sleeps = make_client()

    class BadRequest(Exception):
        status_code = 400

    mock_client.chat.completions.create.side_effect = BadRequest("bad request")

    with pytest.raises(LLMError, match="bad request"):
        client.complete("ping")
    assert mock_client.chat.completions.create.call_count == 1
    assert sleeps == []


def test_complete_retries_with_larger_budget_when_output_was_truncated():
    client, mock_client, _ = make_client()
    mock_client.chat.completions.create.side_effect = [
        response_with('{"title":', finish_reason="length"),
        response_with('{"title": "Complete"}', finish_reason="stop"),
    ]

    assert client.complete("Write JSON", max_tokens=1024) == '{"title": "Complete"}'
    budgets = [call.kwargs["max_tokens"] for call in mock_client.chat.completions.create.call_args_list]
    assert budgets == [1024, 2048]


def test_complete_caps_output_budget_to_context():
    mock_client = Mock()
    client = LLMClient("http://localhost:5001/v1", client=mock_client, context_size=2048)
    mock_client.chat.completions.create.return_value = response_with("ok")

    client.complete("x" * 3000, max_tokens=4096)

    assert mock_client.chat.completions.create.call_args.kwargs["max_tokens"] < 2048


# ---------------------------------------------------------------------------
# complete_json()
# ---------------------------------------------------------------------------
def test_complete_json_succeeds_with_fence_wrapped_json():
    client, mock_client, _ = make_client()
    mock_client.chat.completions.create.return_value = response_with(
        '```json\n{"title": "Book One"}\n```'
    )

    result = client.complete_json("Give me the title")

    assert result == {"title": "Book One"}
    assert mock_client.chat.completions.create.call_count == 1
    # The prompt must demand JSON-only output.
    prompt = mock_client.chat.completions.create.call_args.kwargs["messages"][0][
        "content"
    ]
    assert "JSON" in prompt
    assert "Give me the title" in prompt


def test_complete_json_retries_after_invalid_json():
    client, mock_client, _ = make_client()
    mock_client.chat.completions.create.side_effect = [
        response_with("not json at all"),
        response_with('{"title": "Book One"}'),
    ]

    result = client.complete_json("Give me the title")

    assert result == {"title": "Book One"}
    assert mock_client.chat.completions.create.call_count == 2
    budgets = [call.kwargs["max_tokens"] for call in mock_client.chat.completions.create.call_args_list]
    assert budgets == [2048, 4096]
    # The second prompt feeds the parse error back to the model.
    second_prompt = mock_client.chat.completions.create.call_args_list[1].kwargs[
        "messages"
    ][0]["content"]
    assert "Your previous response was invalid" in second_prompt
    assert "Expecting value" in second_prompt  # json.JSONDecodeError message


def test_complete_json_retries_after_schema_failure_and_feeds_error_back():
    client, mock_client, _ = make_client()
    spec = {"title": {"type": str}, "chapters": {"type": list, "min_length": 1}}

    def validator(obj):
        validate_schema(obj, spec)

    mock_client.chat.completions.create.side_effect = [
        response_with('{"title": "Book One", "chapters": []}'),
        response_with('{"chapters": ["ch1"]}'),
        response_with('{"title": "Book One", "chapters": ["ch1", "ch2"]}'),
    ]

    result = client.complete_json("Outline it", schema_validator=validator)

    assert result == {"title": "Book One", "chapters": ["ch1", "ch2"]}
    assert mock_client.chat.completions.create.call_count == 3
    # Each failed attempt's error message is fed back into the next prompt.
    prompts = [
        call.kwargs["messages"][0]["content"]
        for call in mock_client.chat.completions.create.call_args_list
    ]
    # Second prompt carries the first attempt's min_length error.
    assert "Your previous response was invalid" in prompts[1]
    assert "at least 1" in prompts[1]
    # Third prompt carries the second attempt's missing-key error.
    assert "Your previous response was invalid" in prompts[2]
    assert "missing required key" in prompts[2]


def test_complete_json_raises_after_max_retries():
    client, mock_client, _ = make_client()
    mock_client.chat.completions.create.return_value = response_with("still not json")

    with pytest.raises(LLMError) as excinfo:
        client.complete_json("Give me the title")
    assert "3 attempt" in str(excinfo.value)
    # The last validation/parse error is surfaced in the raised message.
    assert "Expecting value" in str(excinfo.value)
    assert mock_client.chat.completions.create.call_count == 3


# ---------------------------------------------------------------------------
# strip_code_fences()
# ---------------------------------------------------------------------------
def test_strip_code_fences_variants():
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('{"a": 1}') == '{"a": 1}'
    assert strip_code_fences('  {"a": 1}  ') == '{"a": 1}'


# ---------------------------------------------------------------------------
# validate_schema()
# ---------------------------------------------------------------------------
SPEC = {
    "title": {"type": str},
    "chapters": {"type": list, "min_length": 1, "max_length": 5},
    "notes": {"type": str, "required": False},
}


def test_validate_schema_missing_required_key_raises():
    with pytest.raises(ValueError, match="missing required key"):
        validate_schema({"chapters": ["a"]}, SPEC)


def test_validate_schema_wrong_type_raises():
    with pytest.raises(ValueError, match=r"key 'title'"):
        validate_schema({"title": 42, "chapters": ["a"]}, SPEC)


def test_validate_schema_list_below_min_length_raises():
    with pytest.raises(ValueError, match="at least 1"):
        validate_schema({"title": "t", "chapters": []}, SPEC)


def test_validate_schema_list_above_max_length_raises():
    with pytest.raises(ValueError, match="at most 5"):
        validate_schema({"title": "t", "chapters": [1, 2, 3, 4, 5, 6]}, SPEC)


def test_validate_schema_valid_object_passes():
    assert validate_schema(
        {"title": "t", "chapters": ["a"], "notes": "n"}, SPEC
    ) is None
    # Optional keys may be absent.
    assert validate_schema({"title": "t", "chapters": ["a"]}, SPEC) is None


def test_validate_schema_non_object_raises():
    with pytest.raises(ValueError, match="expected a JSON object"):
        validate_schema(["not", "an", "object"], SPEC)


# --- T-BE-001-A tests ---
def test_complete_retries_on_null_content_then_succeeds():
    client, mock_client, sleeps = make_client()
    mock_client.chat.completions.create.side_effect = [
        response_with(None),
        response_with("ok"),
    ]

    assert client.complete("ping") == "ok"
    assert mock_client.chat.completions.create.call_count == 2
    # Null content is retried with exponential backoff, like a 5xx.
    assert sleeps == [1.0]


def test_complete_raises_llm_error_after_max_retries_on_null_content():
    client, mock_client, sleeps = make_client()
    mock_client.chat.completions.create.return_value = response_with(None)

    with pytest.raises(LLMError) as excinfo:
        client.complete("ping")
    assert "3 attempt" in str(excinfo.value)
    assert "unusable content" in str(excinfo.value)
    assert mock_client.chat.completions.create.call_count == 3
    assert sleeps == [1.0, 2.0]


def test_complete_raises_llm_error_on_empty_content():
    # Both the empty string and whitespace-only content are rejected.
    for content in ("", "   "):
        client, mock_client, sleeps = make_client()
        mock_client.chat.completions.create.return_value = response_with(content)

        with pytest.raises(LLMError, match="3 attempt"):
            client.complete("ping")
        assert mock_client.chat.completions.create.call_count == 3
        assert sleeps == [1.0, 2.0]


def test_complete_json_retries_on_null_content():
    client, _, _ = make_client()
    complete_mock = Mock(side_effect=[None, '{"title": "Book One"}'])
    with patch.object(client, "complete", complete_mock):
        result = client.complete_json("Give me the title")

    assert result == {"title": "Book One"}
    assert complete_mock.call_count == 2
    # The non-str raw becomes a ValueError and is fed back into the prompt.
    second_prompt = complete_mock.call_args_list[1].args[0]
    assert "Your previous response was invalid" in second_prompt
    assert "expected a string response" in second_prompt


def test_complete_json_raises_llm_error_not_attributeerror_on_persistent_null():
    client, _, _ = make_client()
    with patch.object(client, "complete", return_value=None):
        # A non-str raw must surface as LLMError (after retrying), never
        # as an escaping AttributeError from strip_code_fences.
        with pytest.raises(LLMError) as excinfo:
            client.complete_json("Give me the title")
    assert "3 attempt" in str(excinfo.value)
    assert "expected a string response" in str(excinfo.value)


# --- In-process llama.cpp runtime tests ---
def test_model_load_is_lazy_and_uses_configured_cuda_settings(tmp_path, monkeypatch):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"test model")
    fake_module = types.ModuleType("llama_cpp")
    fake_module.llama_supports_gpu_offload = Mock(return_value=True)
    native_model = Mock()
    native_model.create_chat_completion.return_value = {
        "choices": [
            {"message": {"content": "loaded"}, "finish_reason": "stop"}
        ]
    }
    fake_module.Llama = Mock(return_value=native_model)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = Mock()
    fake_torch.cuda.is_available.return_value = True
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    client = LLMClient(model_path, context_size=12288, gpu_layers=-1)
    assert client._model is None
    assert client.complete("ping") == "loaded"
    fake_module.Llama.assert_called_once_with(
        model_path=str(model_path),
        n_ctx=12288,
        n_gpu_layers=-1,
        flash_attn=False,
        verbose=False,
    )


def test_model_load_passes_flash_attention(tmp_path, monkeypatch):
    model_path = tmp_path / "model.gguf"
    model_path.write_text("fake", encoding="utf-8")
    fake_module = types.ModuleType("llama_cpp")
    fake_module.llama_supports_gpu_offload = Mock(return_value=True)
    native_model = Mock()
    native_model.create_chat_completion.return_value = {
        "choices": [{"message": {"content": "loaded"}, "finish_reason": "stop"}]
    }
    fake_module.Llama = Mock(return_value=native_model)
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = Mock()
    fake_torch.cuda.is_available.return_value = True
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    LLMClient(model_path, flash_attn=True).complete("ping")

    assert fake_module.Llama.call_args.kwargs["flash_attn"] is True


def test_model_load_refuses_cpu_only_backend(tmp_path, monkeypatch):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"test model")
    fake_module = types.ModuleType("llama_cpp")
    fake_module.llama_supports_gpu_offload = Mock(return_value=False)
    fake_module.Llama = Mock()
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = Mock()
    fake_torch.cuda.is_available.return_value = True
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    client = LLMClient(model_path, gpu_layers=-1)
    with pytest.raises(LLMError, match="without GPU offload support"):
        client.complete("ping")
    fake_module.Llama.assert_not_called()


def test_model_load_refuses_when_torch_cannot_access_cuda(tmp_path, monkeypatch):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"test model")
    fake_module = types.ModuleType("llama_cpp")
    fake_module.llama_supports_gpu_offload = Mock(return_value=True)
    fake_module.Llama = Mock()
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = Mock()
    fake_torch.cuda.is_available.return_value = False
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    client = LLMClient(model_path, gpu_layers=-1)
    with pytest.raises(LLMError, match="CUDA is unavailable to PyTorch"):
        client.complete("ping")
    fake_module.Llama.assert_not_called()


def test_close_releases_native_model():
    client, _, _ = make_client()
    native_model = Mock()
    client._model = native_model

    client.close()

    native_model.close.assert_called_once_with()
    assert client._model is None


def test_native_errors_are_not_retried():
    assert LLMClient._is_retryable(RuntimeError("model load failed")) is False
