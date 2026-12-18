"""Préparation et validation des données au format conversationnel TRL.

Format attendu (une ligne JSON par exemple) :
    {"messages": [{"role": "system", "content": "..."},
                  {"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}

Le chat template du modèle est appliqué automatiquement par SFTTrainer.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROLES = {"system", "user", "assistant"}


def validate_example(ex: dict) -> list[str]:
    """Renvoie la liste des problèmes (vide si l'exemple est valide)."""
    msgs = ex.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ["'messages' absent ou vide"]
    errors = []
    for i, m in enumerate(msgs):
        if m.get("role") not in ROLES:
            errors.append(f"message {i} : rôle invalide {m.get('role')!r}")
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            errors.append(f"message {i} : contenu vide")
    roles = [m.get("role") for m in msgs if m.get("role") != "system"]
    if not roles or roles[0] != "user":
        errors.append("le premier message non-système doit venir de 'user'")
    if roles and roles[-1] != "assistant":
        errors.append("le dernier message doit venir de 'assistant'")
    if any(a == b for a, b in zip(roles, roles[1:])):
        errors.append("deux messages consécutifs du même rôle")
    return errors


def to_prompt_completion(ex: dict) -> dict:
    """messages -> {"prompt": [...], "completion": [dernière réponse]}.

    Avec ce format, SFTTrainer ne calcule la perte que sur la complétion
    (completion_only_loss), quel que soit le chat template du modèle.
    """
    msgs = ex["messages"]
    return {"prompt": msgs[:-1], "completion": [msgs[-1]]}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def qa_csv_to_messages(path: str | Path, system_prompt: str | None = None,
                       question_col: str = "question", answer_col: str = "answer") -> list[dict]:
    """Convertit un CSV question/réponse en exemples conversationnels."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
            msgs += [{"role": "user", "content": r[question_col].strip()},
                     {"role": "assistant", "content": r[answer_col].strip()}]
            rows.append({"messages": msgs})
    return rows


def split(rows: list[dict], eval_ratio: float = 0.1, seed: int = 42) -> tuple[list[dict], list[dict]]:
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n_eval = max(1, int(len(rows) * eval_ratio)) if len(rows) > 1 else 0
    return rows[n_eval:], rows[:n_eval]


def main() -> None:
    """python -m finetune.data <entrée.csv|jsonl> : valide, découpe, écrit train/eval sur le NAS."""
    import argparse

    from .paths import data_root

    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--system", default=None, help="prompt système à ajouter (CSV seulement)")
    p.add_argument("--eval-ratio", type=float, default=0.1)
    args = p.parse_args()

    src = Path(args.input)
    rows = qa_csv_to_messages(src, args.system) if src.suffix == ".csv" else read_jsonl(src)
    bad = {i: e for i, ex in enumerate(rows) if (e := validate_example(ex))}
    for i, errs in bad.items():
        print(f"exemple {i} ignoré : {'; '.join(errs)}")
    rows = [ex for i, ex in enumerate(rows) if i not in bad]
    train, evals = split(rows, args.eval_ratio)
    out = data_root() / "datasets"
    write_jsonl(train, out / "train.jsonl")
    write_jsonl(evals, out / "eval.jsonl")
    print(f"{len(train)} train / {len(evals)} eval -> {out}")


if __name__ == "__main__":
    main()
