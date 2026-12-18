# llm-finetuning-hf

Fine-tuning supervisé (SFT) d'un LLM open source avec **LoRA** via TRL + PEFT, puis publication sur le Hugging Face Hub.
Le modèle par défaut est `Qwen/Qwen2.5-0.5B-Instruct`, et le dataset d'exemple est un Q&A en français sur les règles du rugby.

## Pipeline

```
CSV question/réponse ─▶ finetune.data ─▶ Z:\essai_mlops\llm-finetuning-hf\datasets\{train,eval}.jsonl
                                              │
                                              ▼
                       finetune.train (SFTTrainer + LoRA) ─▶ Z:\essai_mlops\llm-finetuning-hf\outputs\<run>\final  (adaptateur, quelques Mo)
                                              │                         │
                                              ▼                         ▼
                       finetune.compare (base vs fine-tuné)      push_to_hub (Fouxy84/<repo>, privé)
```

## Données sur le NAS

```
Z:\essai_mlops\llm-finetuning-hf\            # DATA_ROOT
├── datasets/train.jsonl, eval.jsonl
├── outputs/<run_name>/          # checkpoints + adaptateur final
└── hf_cache/                    # optionnel : HF_HOME=Z:\essai_mlops\llm-finetuning-hf\hf_cache
```

Le cache des modèles (`HF_HOME`) peut aussi aller sur le NAS, mais le chargement sera plus lent qu'en local. Avec un SSD local, garde le cache en local et mets seulement les datasets et les sorties sur `Z:`.

## Démarrage

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -e ".[dev]"            # installer d'abord torch avec CUDA : https://pytorch.org/get-started
pytest
$env:DATA_ROOT = "Z:\essai_mlops\llm-finetuning-hf"
python -m finetune.data examples/rugby_qa.csv --system "Tu es un expert des règles du rugby."
python -m finetune.train --config configs/sft_lora.yaml
python -m finetune.compare --n 5
```

Pour publier : `huggingface-cli login`, puis `hub.push_to_hub: true` dans la config.

## Choix techniques

- **Format prompt/completion** : les exemples `messages` sont convertis pour que la perte ne porte que sur la réponse de l'assistant. Contrairement à `assistant_only_loss`, ça ne dépend pas de balises `{% generation %}` dans le chat template.
- **LoRA `all-linear`, r = 16** : environ 1 % des paramètres sont entraînés, et l'adaptateur pèse quelques Mo.
- **bf16** activé automatiquement si le GPU le supporte, fp32 sinon.
- Compatible **transformers 5** (`warmup_steps` accepte une fraction, `warmup_ratio` n'existe plus).

## État

- Tests unitaires des données : OK
- Entraînement et comparaison validés de bout en bout sur un mini-modèle Qwen2 local. Le vrai `Qwen2.5-0.5B-Instruct` reste à lancer sur ta machine.
- Les 6 Q&A d'exemple servent à tester la chaîne : il en faut plusieurs centaines pour un effet visible.

## Pistes

1. Construire un vrai dataset rugby (règlement World Rugby, Q&A générées puis relues) et l'héberger sur le Hub
2. QLoRA 4 bits (bitsandbytes) pour passer à un modèle 3B ou 7B
3. Évaluation chiffrée (exactitude jugée par un LLM, ROUGE) au lieu de la comparaison à l'œil
4. DPO sur des paires de réponses préférées/rejetées
5. Fusion de l'adaptateur et export GGUF pour Ollama (lien avec le projet Bastion)
