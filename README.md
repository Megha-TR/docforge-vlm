# DocForge-VLM

## Current goal: obvious document issues

The scope has been narrowed after the joint tamper-learning diagnostics failed.
DocForge now provides evidence-based arithmetic/date checks on supplied extracted
fields and an experimental Qwen visual check for duplicated fields, conspicuous
font mismatches, and colored background patches. **This reduced goal is not yet
fully validated.** The fixed 72-image visual test completed: Qwen predicted none for every image
and missed all 36 issues. No visual category passed the preset screen.
See [measured visual results](docs/VISUAL_ISSUE_RESULTS.md).
See [the reduced scope, usage and completion criteria](docs/DOCUMENT_ISSUES.md).
The older tamper experiments below are retained as research history.

DocForge extracts structured fields from synthetic ID cards, invoices and bank
statements, and studies whether a vision-language model can detect controlled
content edits. It uses Qwen2-VL-2B-Instruct with LoRA on a T4 GPU.

**Current workflow: [corrected joint-task pilot](docs/JOINT_EXPERIMENT.md)** ·
[GPU observations](docs/GPU_RUN_LOG.md) ·
[extraction-only experiment](docs/EXTRACTION_FIRST.md)

## What is implemented

- Three document types, four layouts, source-isolated splits, and edit masks.
- Font replacement, field replacement and copy-move edits. Blur, dimming and JPEG
  compression are benign capture conditions and do not change the tamper label.
- Image-aware LoRA training, assistant-only loss, validation-selected checkpoints,
  gradient/loss logs, and a mandatory small training-set learning check.
- Zero-shot versus joint LoRA evaluation and a matched extraction-only ablation.
- Strict JSON/schema checks, field scores, tamper precision/recall/F1, false alarms,
  coverage, edit-type accuracy, complete-document accuracy and raw failure cases.
- Config/data/checkpoint fingerprints, source/package provenance, and actual image
  inference through `scripts/predict.py`.

The first T4 **extraction learning diagnostic passed on 16 training invoices**.
The zero-shot extraction baseline also completed: field exact match was 96.875%
on seen clean invoices and 100% on the other three small synthetic test views.
The first joint training diagnostic reached perfect field extraction but only 50%
tamper accuracy, so its learning gate stopped full training. A longer diagnostic
was interrupted at the user's request. The completed v6 diagnostic used task-balanced
loss: field extraction remained 100%, but tamper accuracy was 66.7% (8/12),
with four missed edits. Its gate also failed. V7 tests more frequent optimizer
updates on the same diagnostic images; its results are pending.
The held-out joint LoRA comparison and ablation are still pending. This does not
establish improved accuracy, real-world forgery detection, or production KYC
readiness. See the [run log](docs/GPU_RUN_LOG.md) for measurements and limitations.
See the [project status and technical decisions](docs/PROJECT_STATUS.md) for the
end-to-end handoff.

## Run the current pilot

Open [DocForge Joint Pilot in Colab](https://colab.research.google.com/github/Megha-TR/docforge-vlm/blob/feat/extraction-first/notebooks/DocForge_Joint_Pilot.ipynb)
and choose a GPU runtime. The notebook streams stage logs, starts with dataset
inspection and a learning diagnostic, then runs the comparison and ablation.
It updates the repaired branch with a fast-forward pull, preserving existing files.
After image inspection and Drive connection, one pipeline cell runs the stages,
stops on a failed gate, backs up each stage and produces an actual prediction demo.

On a CUDA machine, from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
python -m pytest -q tests
python scripts/joint_experiment.py prepare --config configs/joint_update_frequency.yaml
python scripts/joint_experiment.py check --config configs/joint_update_frequency.yaml
# Inspect images and targets, then:
python scripts/run_joint_pipeline.py --config configs/joint_update_frequency.yaml --prepared --backup-dir /path/to/backups
```

The fixed pilot uses 96 training sources, 24 validation sources, and 12 sources per
seen/unseen test family, with paired test conditions. It is a debugging experiment
with small test support. Stages refuse to overwrite existing checkpoints/results;
choose a fresh run directory when changing the experiment. Dataset generation and
ordinary regression tests run on CPU; model training/inference require CUDA.

After training, run an actual prediction:

```bash
python scripts/predict.py --task joint --checkpoint outputs/joint-pilot-v7/adapter_joint/best --image path/to/document.png
```

## Decisions and limits

Qwen2-VL-2B and attention LoRA keep the experiment within a T4 budget. JSON outputs
make extraction and classification measurable. Synthetic sources provide known edit
histories and permit layout holdouts, but cannot establish legal authenticity or
real fraud detection. Masks record synthetic edits; the model does not predict
localization masks. No confidence calibration or rationale quality is claimed.

Clean/noisy and unseen/adversarial test views share sources, so they are paired
conditions rather than independent samples. Model selection uses validation loss;
test results must not be used to tune the model. The extraction-only ablation uses
identical images and training budgets to measure task interference.

## Repository

| Path | Purpose |
|---|---|
| `docforge/joint/` | Current data, metrics and experiment orchestration |
| `docforge/extraction/` | Narrow invoice-extraction diagnostic and experiment |
| `docforge/train/`, `docforge/models/` | Multimodal SFT and LoRA model loading |
| `configs/`, `scripts/`, `notebooks/` | Reproducible entry points |
| `tests/` | Regression checks and optional tiny-model integration check |
| `outputs/` | Generated data, checkpoints and reports; gitignored |

The original `DocForge_Colab_Train.ipynb` and saved outputs are historical. Use the
current pilot above for new work. [Repair notes](docs/REPAIR_NOTES.md) explain the
prior label/training/evaluation defects; [research notes](docs/RESEARCH_NOTES.md)
record the project motivation and hypotheses. Historical predictions must never
be paired with newly generated gold data.

## License

MIT. Synthetic research/portfolio project; not a production KYC system.
