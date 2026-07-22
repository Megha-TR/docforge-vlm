# Where to get a free / cheap T4 GPU

Your laptop has **no NVIDIA GPU**, so train DocForge in the cloud. Easiest options:

## 1) Google Colab (recommended for you)

1. Go to [https://colab.research.google.com](https://colab.research.google.com)
2. Upload `notebooks/DocForge_Colab_Train.ipynb` **or** open from GitHub after you push
3. `Runtime` → `Change runtime type` → Hardware accelerator: **T4 GPU**
4. Run all cells

| Plan | GPU | Notes |
|------|-----|--------|
| **Colab Free** | Often **T4** when available | Sessions disconnect; queues at peak hours |
| Colab Pro | More reliable T4/A100 | Paid, optional |

If you get CPU-only: disconnect runtime, wait a few minutes, try again, or try off-peak (early morning IST).

**Open this notebook from GitHub (after push):**  
Colab → File → Open notebook → GitHub → `Megha-TR/docforge-vlm` → `notebooks/DocForge_Colab_Train.ipynb`

## 2) Kaggle Notebooks (also free T4)

1. [https://www.kaggle.com](https://www.kaggle.com) → Create account → Verify phone (required for GPU)
2. Code → New Notebook → Settings → Accelerator: **GPU T4 x2** (or GPU P100)
3. Add the GitHub repo as a dataset or `!git clone ...`
4. Run the same train/eval commands as in the Colab notebook

Kaggle weekly GPU quota is often more predictable than free Colab.

## 3) Other options (if free tiers fail)

- **Lightning Studios / Modal / RunPod / Vast.ai** — cheap on-demand T4/A10 (~$0.2–0.5/hr)
- College lab GPU / friend’s machine with CUDA

## What to run first

In the Colab notebook, leave:

```python
SMOKE_RUN = True   # ~10–20 min sanity check
RUN_ZERO_SHOT = True
```

After smoke works, set `SMOKE_RUN = False` for a full training run (longer; keep the tab awake).

## Expected time (T4)

| Stage | Smoke | Full |
|-------|-------|------|
| Generate data | ~1–2 min | ~1–2 min |
| LoRA train | ~10–25 min | ~1–3 hr |
| Eval (3 splits) | ~15–40 min | similar |
| Zero-shot eval | ~15–40 min | similar |

## After training

Download from Colab:

- `outputs/metrics/comparison.json`
- `outputs/lora-qwen2vl-2b/` (LoRA adapter)
- Fill `outputs/EXPERIMENT_LOG.md` on your laptop
