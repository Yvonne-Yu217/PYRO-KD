"""Refused, filtered and empty API replies are failures; provider metadata is kept.

Fake transports and a placeholder key only: nothing here reaches the network.
"""
import json

import pytest

from src.generation import backends
from src.generation.outputs import is_success, settled_ids

USAGE = {"prompt_tokens": 100, "completion_tokens": 8}
GEMINI_USAGE = {"promptTokenCount": 100, "candidatesTokenCount": 8}


def openai_reply(content, finish="stop", **message):
    return {"model": "gpt-test-2024-01-01", "usage": USAGE,
            "choices": [{"message": {"content": content, **message}, "finish_reason": finish}]}


def gemini_reply(text=None, finish="STOP"):
    candidate = {"finishReason": finish}
    if text is not None:
        candidate["content"] = {"parts": [{"text": text}]}
    return {"modelVersion": "gemini-test-001", "usageMetadata": GEMINI_USAGE, "candidates": [candidate]}


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")

    def call(cls, reply):
        calls = []

        def transport(*args):
            calls.append(args)
            return reply
        backend = cls("requested-alias", {"spend_cap_usd": 1.0, "ledger_path": str(tmp_path / "ledger.json"),
                                          "prices": {"input_per_million": 1.0, "output_per_million": 1.0}},
                      transport=transport)
        result = backend.generate([backends.GenRequest("a", "describe", [], None, 64)])[0]
        return result, len(calls), backend
    return call


OPENAI, GEMINI = backends.OpenAIBackend, backends.GeminiBackend


@pytest.mark.parametrize("cls, reply, error", [
    (OPENAI, openai_reply(None, "content_filter"), "blocked: finish_reason=content_filter"),
    (OPENAI, openai_reply("A partial", "content_filter"), "blocked: finish_reason=content_filter"),
    (OPENAI, openai_reply(None, refusal="I cannot help."), "blocked: refusal: I cannot help."),
    (OPENAI, openai_reply(None), "empty_reply:"),
    (OPENAI, openai_reply("  \n "), "empty_reply:"),
    (GEMINI, gemini_reply(finish="SAFETY"), "blocked: finishReason=SAFETY"),
    (GEMINI, gemini_reply("A partial", finish="RECITATION"), "blocked: finishReason=RECITATION"),
    (GEMINI, gemini_reply(), "empty_reply:"),
    (GEMINI, {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 100}},
     "blocked: promptFeedback.blockReason=SAFETY"),
], ids=["openai_filter", "openai_partial_filter", "openai_refusal", "openai_null", "openai_blank",
        "gemini_safety", "gemini_partial_recitation", "gemini_empty", "gemini_prompt_block"])
def test_blocked_or_empty_reply_is_a_retryable_failure(run, cls, reply, error):
    result, calls, backend = run(cls, reply)
    row = {"id": "a", "temperature": 0.0, "max_new_tokens": 64, **result.to_dict()}
    assert result.error.startswith(error)
    assert not is_success(row)
    assert "a" not in settled_ids([row], 64, 0.0)[0]  # a later run asks again
    assert calls == 1  # not resent within the same request
    assert backend.ledger.spent() > 0  # the attempt is still charged


@pytest.mark.parametrize("cls, reply, model, finish", [
    (OPENAI, openai_reply("A dog runs."), "gpt-test-2024-01-01", "stop"),
    (GEMINI, gemini_reply("A dog runs."), "gemini-test-001", "STOP"),
], ids=["openai", "gemini"])
def test_success_records_provider_model_tokens_and_finish_reason(run, cls, reply, model, finish):
    result, _, backend = run(cls, reply)
    row = result.to_dict()
    assert result.error is None and "error" not in row
    assert (row["provider_model"], row["finish_reason"]) == (model, finish)
    assert (row["input_tokens"], row["new_tokens"]) == (100, 8)
    assert backend.model_id == "requested-alias"
    json.dumps(row)


@pytest.mark.parametrize("cls, reply", [
    (OPENAI, openai_reply("A dog", "length")), (GEMINI, gemini_reply("A dog", finish="MAX_TOKENS")),
    (OPENAI, openai_reply(None, "length")),
], ids=["openai", "gemini", "openai_empty"])
def test_token_limit_stays_a_token_limit_failure(run, cls, reply):
    result, _, _ = run(cls, reply)
    assert result.hit_token_limit and result.error.startswith("hit_token_limit:")


def test_local_results_gain_no_api_fields():
    row = backends.EchoBackend("echo", {}).generate([backends.GenRequest("a", "p")])[0].to_dict()
    assert not {"provider_model", "input_tokens", "finish_reason"} & set(row)
