# DocForge: current project status

DocForge is a document extraction and reference-review prototype. It uses
Qwen2-VL to read document images into structured JSON, compares extracted fields
with supplied expected values, and runs deterministic consistency checks.

## Current workflow

1. Upload an invoice, ID-card or bank-statement image.
2. Click **Extract and review** to run Qwen inference, or paste saved extraction JSON.
3. Supply reference JSON for the fields to compare.
4. Review matches, mismatches, unavailable values and consistency findings beside
   the document image. Each difference retains the reference and extracted values.
5. Replace the image to review another version. The reference is retained; old
   extraction and findings are cleared. Extraction is always button-triggered.

Run `python scripts/review_app.py`, or open `notebooks/DocForge_Review.ipynb`.
No model training is part of this workflow.

## Implemented

- Side-by-side document image and structured extraction JSON.
- Optional extraction-only invoice LoRA adapter; base Qwen mode for three document types.
- Reference comparison for supplied fields, including names, identifiers, dates and amounts.
- Decimal amount comparison; text comparison preserves meaningful identifier differences.
- Invoice total, bank balance and date-order consistency checks.
- Explicit missing-value review and evidence containing the actual compared values.
- Preserved references and cleared stale results when the input image changes.
- Inputs locked during inference, with controls restored after errors.

## Verification

71 repository tests passed in the recorded local run. The live local interface
was checked in a browser and through its API for reference differences, arithmetic
checks, missing operands and image replacement. Earlier T4 experiments demonstrated
Qwen extraction on synthetic documents. A fresh real-Qwen invocation through the
new interface is still pending; the recorded attempt was blocked by Colab GPU
usage limits. See [the verification record](REVIEW_VERIFICATION.md).

These measurements do not establish real-document accuracy. Consistency checks
operate on supplied/extracted values and require the necessary operands; references
must be provided by the user. Results are field differences and consistency findings,
not a standalone determination of document authenticity.

## Technical decisions

| Component | Decision |
|---|---|
| Visual extraction | Qwen2-VL-2B-Instruct with an existing optional invoice LoRA adapter. |
| Structured output | JSON retains field names, visible values and nulls for unavailable data. |
| Comparison | Ordinary Python code; only explicitly supplied reference fields are compared. |
| Numeric handling | Decimal arithmetic with an explicit supported monetary format. |
| Interface | Lightweight Gradio interface; saved-JSON review works without a GPU. |
| Compute | CUDA is used for new Qwen inference only; comparison needs no GPU or training. |
| Provenance | Source in Git; large model/run artifacts in the existing Drive backups. |

Historical research material is indexed in [the archive](archive/README.md).
The archive's earlier scope estimates and outstanding experiments are not the
current application roadmap.
