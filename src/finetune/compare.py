"""Compare les réponses du modèle de base et du modèle fine-tuné sur les questions d'évaluation.

    python -m finetune.compare --config configs/sft_lora.yaml --n 5
"""
from __future__ import annotations

import argparse

from .data import read_jsonl
from .paths import data_root, resolve
from .train import load_config


def generate(model, tok, messages: list[dict], max_new_tokens: int = 256) -> str:
    import torch

    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sft_lora.yaml")
    p.add_argument("--n", type=int, default=5)
    args = p.parse_args()
    cfg = load_config(args.config)

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], device_map="auto")
    adapter = data_root() / "outputs" / cfg["run_name"] / "final"

    examples = read_jsonl(resolve(cfg["data"]["eval_file"]))[: args.n]
    prompts = [[m for m in ex["messages"] if m["role"] != "assistant"] for ex in examples]
    base_answers = [generate(base, tok, msgs) for msgs in prompts]

    tuned = PeftModel.from_pretrained(base, str(adapter))
    for ex, msgs, before in zip(examples, prompts, base_answers):
        print("=" * 80)
        print("Q :", msgs[-1]["content"])
        print("\n[attendu]   ", ex["messages"][-1]["content"])
        print("\n[base]      ", before)
        print("\n[fine-tuné] ", generate(tuned, tok, msgs))


if __name__ == "__main__":
    main()
