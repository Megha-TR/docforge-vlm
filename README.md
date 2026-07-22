# DocForge-VLM

Research-style project: **LoRA fine-tune an open Vision-Language Model** for KYC-style document field extraction **and** image tamper / forgery detection — with evaluation on clean, noisy, and adversarial inputs.

Built as portfolio evidence for applied DL roles (document intelligence, identity verification, VLMs) where API-only / RAG-only projects are not enough.

## Why this project

| Capability | What we do |
|---|---|
| Train (not just call APIs) | SFT + LoRA on Qwen2-VL-2B-Instruct |
| Document understanding | Structured field extraction as JSON |
| Forgery / tamper signal | Authentic vs tampered classification + short rationale |
| Research mindset | Ablations + failure analysis + hard eval splits |
| Reproducibility | Config-driven train/eval, logged metrics |

## Project structure

```
docforge-vlm/
├── configs/                 # Train & eval YAML configs
├── data/                    # Generated datasets (gitignored contents)
├── docforge/
│   ├── data/                # Synthetic doc + forgery generators
│   ├── models/              # Model load / LoRA wiring
│   ├── train/               # SFT training loop
│   ├── eval/                # Clean / noisy / adversarial harness
│   └── utils/               # Metrics, I/O, prompts
├── notebooks/               # Colab training notebook
├── scripts/                 # CLI entrypoints
└── outputs/                 # Checkpoints & metrics (gitignored)
```

## Quick start (local CPU — data + smoke eval)

```bash
cd "/home/megha-tr/Desktop/ML project"
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 1) Generate synthetic dataset (CPU, ~1–2 min)
python scripts/generate_data.py --config configs/data.yaml

# 2) Smoke-test metrics on a tiny mock prediction file
python scripts/eval.py --config configs/eval.yaml --predictions data/processed/mock_predictions.jsonl
```

## Training (GPU required — Colab T4 / Kaggle / cloud)

Local machine has **no NVIDIA GPU**. See **[`docs/GET_A_GPU.md`](docs/GET_A_GPU.md)** for free T4 options.

**Fastest path:**

1. Get a free T4 on [Google Colab](https://colab.research.google.com) or [Kaggle](https://www.kaggle.com)
2. Open `notebooks/DocForge_Colab_Train.ipynb` (File → Open from GitHub after push)
3. Set `SMOKE_RUN = True` for the first run, then `False` for full training

Or on any CUDA box:

```bash
pip install -r requirements.txt
python scripts/generate_data.py --config configs/data.yaml
python scripts/train.py --config configs/train_lora.yaml
python scripts/eval.py --config configs/eval.yaml --checkpoint outputs/lora-qwen2vl-2b
```

No git? Bundle for upload: `bash scripts/make_colab_zip.sh`

Expected GPU: **T4 16GB** is enough for Qwen2-VL-2B + LoRA (batch size 1–2, grad accum 8).

## Method (short)

1. **Synthetic documents** — ID cards / invoices / bank-statement-like layouts with known ground-truth fields.
2. **Tampering operators** — font swap, pasted field, JPEG recompress, copy-move crop, glare/blur overlays.
3. **Targets** — model outputs JSON: `{fields, is_tampered, tamper_type, confidence, rationale}`.
4. **Baseline** — zero-shot Qwen2-VL-2B prompts (no training).
5. **Fine-tune** — LoRA SFT on train split.
6. **Eval harness** — clean / noisy / adversarial splits; field F1, tamper F1, JSON validity, latency.

## Metrics we report

- Field extraction: exact-match + token-level F1 (per field + micro)
- Tamper detection: precision / recall / F1
- Robustness delta: clean → noisy → adversarial drop
- JSON parse success rate
- Optional: inference latency (ms/image)

## What to put on your resume (after you run it)

> Fine-tuned Qwen2-VL-2B with LoRA for joint document field extraction and tamper detection; built synthetic forgery operators and an adversarial eval harness; improved tamper F1 from X→Y on hard splits vs zero-shot baseline.

Fill in X/Y from your `outputs/metrics/` tables.

## Design choices

- **Qwen2-VL-2B** — small enough for T4, strong multimodal baseline, Hugging Face native.
- **LoRA / PEFT** — portfolio-relevant; full FT is unnecessary and GPU-heavy.
- **Synthetic data first** — controllable labels for forgery types; swap in real public datasets (FUNSD/SROIE) later.
- **JSON targets** — forces structured outputs; easy automated scoring.

## License

MIT — for personal portfolio / research learning. Do not claim this as production KYC.
