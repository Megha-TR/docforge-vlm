# Extraction-first experiment

The active experiment extracts four invoice fields: `vendor`, `invoice_id`, `date`,
and `total_amount`. It predicts only `{"fields": {...}}`. Confidence, rationale,
and authenticity are excluded from this task. The historical joint extraction /
manipulation experiment remains available in the old configurations and notebooks;
its labels and old scores are not evidence of real fraud detection.

## What is implemented

- Deterministic synthetic invoice sources, four explicit layout families, and a
  fixed seed. Layouts 0/1 appear in training/validation; 2/3 appear only in unseen
  test splits. This is a small controlled synthetic benchmark, not real-world
  generalization evidence.
- Source groups are assigned before capture variants. Each test source has paired
  clean/degraded images with identical field values. Blur, dimming, and JPEG
  compression are benign capture conditions; no forgery label is assigned.
- Validation documents are disjoint from training. Evaluation includes both seen
  and unseen layouts. The first 16 clean training sources form the overfit subset.
- Shared image/chat collation with answer-only supervision, preserved image tokens,
  and task-specific prompts. Baseline and LoRA use the same prompt, data, resolution
  budget, and greedy decoding.
- A predeclared overfit gate: at least 95% field exact match and 100% valid schema
  on the 16 training examples. Full training refuses to start until this diagnostic
  passes. Memorization is not held-out performance. Inspect the loss/gradient
  history and decoded predictions, not just the gate boolean.
- Full training chooses `adapter/best` using validation loss; the held-out comparison
  evaluates that checkpoint, never a test-selected checkpoint.
- Optional Tesseract plus label-based parsing baseline. It uses no template
  coordinates, and is not claimed as an optimized OCR system.
- Dataset/image hashes, frozen configuration, source hashes, package versions,
  checkpoint fingerprints, raw predictions, per-field metrics, failure examples,
  GPU name, peak allocated GPU memory, and per-image latency.

## Run

Use Python 3.10+ and run commands from the repository root. Install the declared
model-library versions in a dedicated environment rather than changing your global
PyTorch installation:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
python -m pytest -q tests
python scripts/extraction_experiment.py prepare
python scripts/extraction_experiment.py check
```

Defaults are 256 training sources, 64 validation sources, and 64 test sources per
layout family (paired clean/degraded). These are starting budgets, not tuned values.
`prepare` creates `outputs/extraction-v1/` and refuses to overwrite any prior run.
Review `data/preview.png` and inspect images/targets in `data/overfit.jsonl` before
training. `readability: unreviewed` is provenance metadata, not a model target or a
claim that every degraded field is readable. The corruption is deliberately moderate;
severe occlusion and unreadable-target annotations are a separate future study.

On a CUDA machine (or use `notebooks/DocForge_Extraction_First.ipynb` in Colab):

```bash
python scripts/extraction_experiment.py baseline
python scripts/extraction_experiment.py overfit
# Continue only if the diagnostic passes and visual/prediction inspection agrees.
python scripts/extraction_experiment.py train
python scripts/extraction_experiment.py evaluate
python scripts/extraction_experiment.py report
```

All stages accept `--config path/to/config.yaml`. Change `run_dir` for a fresh
experiment. Frozen configurations and output guards prevent accidental replacement
of results or mixing predictions with regenerated gold. Do not edit generated JSONL
files in place; update the generator/config and prepare a fresh run instead.

For the optional OCR baseline, install the Tesseract executable and English language
data with your system package manager, then run:

```bash
python scripts/extraction_experiment.py ocr
python scripts/extraction_experiment.py report
```

The script errors clearly if Tesseract is absent; it never substitutes gold fields
for OCR predictions. GPU stages likewise stop if CUDA is absent. No paid GPU service
is started automatically.

## Interpret results

`REPORT.md` includes only measured held-out results; absent systems say `pending`.
`failure_cases.json` links failed outputs to their gold and image. Each system's
`metrics.json` includes per-field exact match and token F1. Strict JSON requires the
whole output to be JSON; Markdown fences and explanatory text fail. Schema requires
exactly the four keys with string/null values. Field exact match normalizes case and
whitespace only; punctuation differences still fail. Document exact match additionally
requires valid schema. Missing and malformed predictions stay in the denominator.

Latency includes preprocessing, generation, and decoding, including the first image;
it excludes model loading. Peak memory is PyTorch allocated memory, not total device
memory. OCR measures CPU subprocess wall time. Compare these with the recorded device
and environment; they are not hardware-independent throughput numbers.

## Follow-up experiments

1. Inspect a successful 16-source run, then run the fixed held-out comparison.
2. Change one variable per fresh run: resolution budget or language-only versus
   additional visual adapters. Keep source datasets identical when comparing runs.
3. Add a real-document task under its own schema and authorized dataset terms.
   [DocVQA](https://site.docvqa.org/datasets/docvqa) is a document QA benchmark, not
   an invoice-field or forgery benchmark; adapting it requires separate task metrics.
4. Revisit manipulation detection as a separate experiment with content edits,
   benign degraded negatives, manipulation-region annotations, and operator/template
   holdouts. Compression, blur, and glare alone must not define a positive fraud label.

Model processing follows the [Qwen model guidance](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)
and [LoRA configuration documentation](https://huggingface.co/docs/peft/en/package_reference/lora).
No improved Qwen accuracy is claimed until a GPU run produces saved predictions.

## Local verification on 19 December 2026

- Generated and verified the default 256-train / 64-validation / 256-test-view dataset.
  Sample sheets from all four layouts were inspected; no clipping was observed.
- The full suite passed 33 tests using Transformers 4.51.3 and PEFT 0.15.2.
  This includes the opt-in tiny real Qwen/PEFT CPU test: image forward pass,
  nonzero adapter gradients, optimizer update, and adapter save/reload equivalence.
  It uses random small weights and is not a pretrained-model accuracy experiment.
- The CUDA preflight correctly rejected a Qwen benchmark on this CPU-only host.
  Tesseract is not installed here; OCR scores also remain pending.

To rerun the model-library integration in the declared environment:

```bash
USE_TF=0 DOCFORGE_MODEL_TESTS=1 python -m pytest -q tests
```
