import json
from pathlib import Path

import pytest

from benchmark_runner import sharegpt_to_guidellm
from benchmark_runner.sharegpt_adapter import ShareGPTAdapter


class Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


def _source(tmp_path):
    source = tmp_path / "sharegpt.json"
    source.write_text(
        json.dumps(
            [
                {
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {"from": "gpt", "value": "reference answer"},
                    ]
                }
                for prompt in ("one", "one two", "one two three", "one two")
            ]
        ),
        encoding="utf-8",
    )
    return source


def test_filter_before_sample_cap_and_use_fixed_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sharegpt_to_guidellm, "load_tokenizer", lambda _: Tokenizer())
    output = tmp_path / "converted.jsonl"
    stats = sharegpt_to_guidellm.convert_sharegpt_to_guidellm(
        _source(tmp_path),
        output,
        "fake-tokenizer",
        max_items=2,
        input_min=2,
        input_max=2,
        output_tokens=64,
    )
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["text"] for record in records] == ["one two", "one two"]
    assert [record["output_tokens_count"] for record in records] == [64, 64]
    assert stats["written"] == 2


@pytest.mark.parametrize(
    "minimum,maximum,expected_prompts",
    [
        (2, 2, ["one two", "one two"]),
        (2, None, ["one two", "one two three", "one two"]),
        (None, 2, ["one", "one two", "one two"]),
    ],
)
def test_input_limits_without_output_override_use_answer_length(
    tmp_path, monkeypatch, minimum, maximum, expected_prompts
):
    monkeypatch.setattr(sharegpt_to_guidellm, "load_tokenizer", lambda _: Tokenizer())
    output = tmp_path / "converted.jsonl"
    sharegpt_to_guidellm.convert_sharegpt_to_guidellm(
        _source(tmp_path),
        output,
        "fake-tokenizer",
        input_min=minimum,
        input_max=maximum,
    )
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["text"] for record in records] == expected_prompts
    assert [record["output_tokens_count"] for record in records] == [2] * len(
        expected_prompts
    )


def test_empty_filter_fails_before_writing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sharegpt_to_guidellm, "load_tokenizer", lambda _: Tokenizer())
    output = tmp_path / "converted.jsonl"
    with pytest.raises(ValueError, match="No ShareGPT samples"):
        sharegpt_to_guidellm.convert_sharegpt_to_guidellm(
            _source(tmp_path), output, "fake-tokenizer", input_min=10
        )
    assert not output.exists()


def test_cache_separates_filters_and_grows_when_more_samples_are_needed(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sharegpt_to_guidellm, "load_tokenizer", lambda _: Tokenizer())
    source = _source(tmp_path)
    adapter = ShareGPTAdapter()
    first = adapter.prepare(
        str(source), tokenizer="fake-tokenizer", max_items=1, input_min=2
    )[0]
    larger = adapter.prepare(
        str(source), tokenizer="fake-tokenizer", max_items=3, input_min=2
    )[0]
    assert larger == first
    assert len(Path(larger).read_text(encoding="utf-8").splitlines()) == 3
    other = adapter.prepare(
        str(source), tokenizer="fake-tokenizer", max_items=1, input_max=2
    )[0]
    assert other != first


def test_load_tokenizer_defaults_and_processor_args_overrides(monkeypatch):
    calls = []

    def fake_from_pretrained(name, **kwargs):
        calls.append((name, kwargs))
        return Tokenizer()

    monkeypatch.setattr(
        sharegpt_to_guidellm.AutoTokenizer, "from_pretrained", fake_from_pretrained
    )

    sharegpt_to_guidellm.load_tokenizer("org/model")
    sharegpt_to_guidellm.load_tokenizer(
        "org/model",
        processor_args={
            "trust_remote_code": False,
            "revision": "main",
            "subfolder": "tok",
        },
    )

    assert calls == [
        ("org/model", {"use_fast": True, "trust_remote_code": True}),
        (
            "org/model",
            {
                "use_fast": True,
                "trust_remote_code": False,
                "revision": "main",
                "subfolder": "tok",
            },
        ),
    ]


def test_sharegpt_adapter_forwards_processor_args_and_keys_cache(tmp_path, monkeypatch):
    seen = []

    def fake_load_tokenizer(name, processor_args=None):
        seen.append((name, processor_args))
        return Tokenizer()

    monkeypatch.setattr(sharegpt_to_guidellm, "load_tokenizer", fake_load_tokenizer)
    source = _source(tmp_path)
    adapter = ShareGPTAdapter()

    default_out = adapter.prepare(
        str(source), tokenizer="org/model", max_items=2, processor_args=None
    )[0]
    empty_args_out = adapter.prepare(
        str(source), tokenizer="org/model", max_items=2, processor_args={}
    )[0]
    assert empty_args_out == default_out

    rev_a_1 = adapter.prepare(
        str(source),
        tokenizer="org/model",
        max_items=2,
        processor_args={"revision": "v1", "use_fast": False},
    )[0]
    rev_a_2 = adapter.prepare(
        str(source),
        tokenizer="org/model",
        max_items=2,
        processor_args={"use_fast": False, "revision": "v1"},
    )[0]
    rev_b = adapter.prepare(
        str(source),
        tokenizer="org/model",
        max_items=2,
        processor_args={"revision": "v2"},
    )[0]

    assert rev_a_1 != default_out
    assert rev_a_2 == rev_a_1
    assert rev_b != rev_a_1
    assert seen == [
        ("org/model", None),
        ("org/model", {"revision": "v1", "use_fast": False}),
        ("org/model", {"revision": "v2"}),
    ]
