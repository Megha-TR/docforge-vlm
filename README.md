# DocForge-VLM

DocForge reads document images with Qwen2-VL, presents structured extraction JSON
beside the image, compares fields with supplied reference values, and runs
arithmetic/date consistency checks. It is a document extraction and review prototype.

## Run the review interface

```bash
python -m pip install -e '.[demo]'
python scripts/review_app.py
```

Open http://127.0.0.1:7860, or use [the Colab review notebook](https://colab.research.google.com/github/Megha-TR/docforge-vlm/blob/feat/extraction-first/notebooks/DocForge_Review.ipynb). Upload an image and either paste its saved extraction
JSON or click **Extract and review** on a CUDA machine. Paste expected values and
click **Compare saved JSON — no GPU**. Pasted JSON review works on CPU and never loads model
weights. No training is started by the application. Image uploads and edits never trigger
inference. A replacement image clears old extraction/results but preserves the
reference; click Extract again when ready. Inputs are temporarily locked during
inference to prevent results from being attached to a different image.

Optional: use the existing extraction-only invoice adapter:

```bash
python scripts/review_app.py --checkpoint /path/to/extraction-gpu-2epoch/overfit_adapter
```

The adapter supports the four invoice fields it was trained on. The base-model
mode supports the three document types and requests optional consistency operands;
that extended prompt is implemented but has not received a new GPU evaluation.

Example extracted JSON:
```json
{"doc_type":"invoice","fields":{"vendor":"Cedar Supplies","invoice_id":"INV-123","subtotal":"100.00","tax":"10.00","total_amount":"150.00"}}
```

Example reference JSON:
```json
{"fields":{"invoice_id":"INV-123","total_amount":"110.00"}}
```

The review shows the amount mismatch (expected 110, extracted 150) independently
of the subtotal-plus-tax inconsistency (calculated 110). It retains both values.
Reference keys that are missing or unreadable in the extraction are unavailable,
not matches. Empty reference sets need review. Names, identifiers and dates use
text comparison with outer whitespace ignored. Supported amounts compare as
Decimals, so 1,000.00 and 1000 match. Other formatting differences require review;
no identity alias or ambiguous date normalization is inferred.

## Consistency checks

- Invoice subtotal + tax against total_amount (one-cent tolerance).
- Bank opening_balance + credits - debits against closing_balance.
- ISO start_date must not follow end_date.

Checks require the necessary operands. Missing values produce not_checked.
These rules verify supplied/extracted values; their correctness does not establish
OCR accuracy or the integrity of the reference. The initial invoice rule assumes
subtotal and tax describe the complete total formula, without unmodelled discounts
or other adjustments. [Detailed rule contracts](docs/DOCUMENT_ISSUES.md).

## Validation and limitations

Extraction was demonstrated on small synthetic documents. The extraction-only
invoice diagnostic achieved 100% training-set field exact match; the zero-shot
invoice test achieved 96.875% field accuracy on its small seen-clean split. These
are not real-document accuracy estimates or a demonstrated LoRA generalization gain.
Reference comparison and consistency checks have CPU regression tests.

The current workflow does not use the failed tamper classifiers. Their code,
notebooks, raw results and Drive backups are retained for reproducibility in the
[historical experiment archive](docs/archive/README.md). No further GPU training
is part of this change.

```bash
python -m pytest -q tests
```

## Current verification

The running local interface has been checked through its API and browser: amount
mismatch, matching identifiers, arithmetic evidence, missing operands and image
replacement preserving the reference. Comparison works without a GPU. The new
Extractor wiring is covered using controlled model responses. A fresh real-Qwen
run through this interface is pending because Colab refused GPU allocation due
to usage limits; no paid compute was purchased. Earlier extraction GPU measurements
remain documented separately and are not a substitute for this pending check.
