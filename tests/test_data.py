from pathlib import Path

import yaml

from finetune.data import qa_csv_to_messages, read_jsonl, split, validate_example, write_jsonl
from finetune.paths import resolve

ROOT = Path(__file__).resolve().parents[1]


def msg(role, content):
    return {"role": role, "content": content}


def test_valid_example():
    ex = {"messages": [msg("system", "Tu es arbitre."), msg("user", "Q"), msg("assistant", "R")]}
    assert validate_example(ex) == []


def test_invalid_examples():
    assert validate_example({}) != []
    assert validate_example({"messages": [msg("assistant", "R")]}) != []
    assert validate_example({"messages": [msg("user", "Q")]}) != []
    assert validate_example({"messages": [msg("user", "Q"), msg("user", "Q2"), msg("assistant", "R")]}) != []
    assert validate_example({"messages": [msg("user", " "), msg("assistant", "R")]}) != []


def test_example_csv_converts_and_validates():
    rows = qa_csv_to_messages(ROOT / "examples" / "rugby_qa.csv", system_prompt="Tu es un expert rugby.")
    assert len(rows) == 6
    assert all(validate_example(r) == [] for r in rows)


def test_split_and_jsonl_roundtrip(tmp_path):
    rows = [{"messages": [msg("user", f"q{i}"), msg("assistant", f"r{i}")]} for i in range(20)]
    train, evals = split(rows, 0.1)
    assert len(train) == 18 and len(evals) == 2
    write_jsonl(train, tmp_path / "t.jsonl")
    assert read_jsonl(tmp_path / "t.jsonl") == train


def test_paths_use_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert resolve("datasets/train.jsonl") == tmp_path / "datasets" / "train.jsonl"


def test_config_keys():
    cfg = yaml.safe_load((ROOT / "configs" / "sft_lora.yaml").read_text(encoding="utf-8"))
    assert {"model", "data", "lora", "training", "hub"} <= cfg.keys()


def test_to_prompt_completion():
    from finetune.data import to_prompt_completion
    ex = {"messages": [msg("system", "S"), msg("user", "Q"), msg("assistant", "R")]}
    out = to_prompt_completion(ex)
    assert out["prompt"] == ex["messages"][:2] and out["completion"] == [msg("assistant", "R")]
