# DocForge-VLM

The current experiment focuses on **structured invoice extraction under capture degradation**:
four fields, a 16-example learning diagnostic, held-out document layouts, and a
reproducible OCR / zero-shot Qwen / LoRA comparison.

**Start here: [Extraction-first workflow](docs/EXTRACTION_FIRST.md).**
The first T4 extraction learning diagnostic passed; held-out comparisons remain pending.
See [GPU run observations](docs/GPU_RUN_LOG.md) and the
[corrected joint-task pilot](docs/JOINT_EXPERIMENT.md).
The original synthetic manipulation experiment below
is retained for history; it does not establish real-world forgery detection.

## Repair status

Training, multimodal collation, synthetic labels, and evaluation have been repaired.
The repair passed 23 CPU regression tests; a fresh Qwen GPU training and evaluation
run is still required before reporting improved model accuracy. Historical notebook
outputs are preserved and describe the earlier code.

- [Repair findings and validation plan](docs/REPAIR_NOTES.md)
- [GPU repair validation notebook](notebooks/DocForge_Repair_Validation.ipynb)
- CPU checks: `python -m pip install -e . pytest`, then `python -m pytest -q tests`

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
cd docforge-vlm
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

## Design choices

- **Qwen2-VL-2B** — small enough for T4, strong multimodal baseline, Hugging Face native.
- **LoRA / PEFT** — portfolio-relevant; full FT is unnecessary and GPU-heavy.
- **Synthetic data first** — controllable labels for forgery types; swap in real public datasets (FUNSD/SROIE) later.
- **JSON targets** — forces structured outputs; easy automated scoring.

## License

MIT — for personal portfolio / research learning. Do not claim this as production KYC.
