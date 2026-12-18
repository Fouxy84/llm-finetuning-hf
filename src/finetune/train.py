"""SFT + LoRA avec TRL.

    python -m finetune.train --config configs/sft_lora.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .data import to_prompt_completion
from .paths import data_root, resolve


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_datasets(cfg: dict):
    from datasets import load_dataset

    d = cfg["data"]
    if d.get("hub_dataset"):
        ds = load_dataset(d["hub_dataset"])
        return ds["train"], ds.get("test")
    files = {"train": str(resolve(d["train_file"]))}
    if d.get("eval_file") and resolve(d["eval_file"]).exists():
        files["eval"] = str(resolve(d["eval_file"]))
    ds = load_dataset("json", data_files=files)
    ds = ds.map(to_prompt_completion, remove_columns=["messages"])
    return ds["train"], ds.get("eval")


def main() -> None:
    import torch
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sft_lora.yaml")
    args = p.parse_args()
    cfg = load_config(args.config)

    train_ds, eval_ds = build_datasets(cfg)
    output_dir = data_root() / "outputs" / cfg["run_name"]
    t = dict(cfg["training"])
    if eval_ds is None:
        t["eval_strategy"] = "no"

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    sft_args = SFTConfig(
        output_dir=str(output_dir),
        run_name=cfg["run_name"],
        bf16=bf16,
        model_init_kwargs={"dtype": torch.bfloat16 if bf16 else torch.float32},
        push_to_hub=cfg["hub"]["push_to_hub"],
        hub_model_id=cfg["hub"]["repo_id"],
        hub_private_repo=cfg["hub"]["private"],
        **t,
    )
    trainer = SFTTrainer(
        model=cfg["model"],
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]),
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(str(output_dir / "final"))  # adaptateur LoRA uniquement (quelques Mo)
    if cfg["hub"]["push_to_hub"]:
        trainer.push_to_hub()
    print(f"Adaptateur sauvegardé dans {output_dir / 'final'}")


if __name__ == "__main__":
    main()
