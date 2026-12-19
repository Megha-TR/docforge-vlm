# DocForge project handoff — 19 December 2026

Current workflow: extraction review, image beside JSON, supplied-reference comparison
and existing consistency checks. Run scripts/review_app.py. Failed visual/tamper
experiments are archived in docs/archive/README.md. No new GPU training is planned.
The sections below retain historical research status; their completion percentages
do not measure the new review workflow.


V6 completed 16 diagnostic epochs on T4 but failed its gate: extraction 100%,
tamper accuracy 8/12, with four false negatives and no false positives.
V7 completed those extra updates but fell to 50% accuracy and zero tamper recall.
The current goal is reduced to obvious document issue checking; see DOCUMENT_ISSUES.md.
Arithmetic/date rules are implemented and tested. The fixed 72-image zero-shot
visual evaluation failed: all 36 issues were missed. See VISUAL_ISSUE_RESULTS.md. Source changes are on `feat/extraction-first`;
`main` and its original notebook have not been replaced. GPU artifacts are in
Google Drive under `MyDrive/DocForge/runs`, outside Git.

## Historical completion assessment (original scope)

An engineering estimate is approximately 85% of the implementation, but only
65–70% of the original research deliverable. These are subjective scope estimates,
not measured progress scores. Calling the original project 80% complete would
overstate its validation: manipulation detection has not passed its training
diagnostic, and the main comparison, ablation and final demo remain unfinished.

## Original goal and end-to-end flow

Given an ID card, invoice or bank-statement image, produce structured JSON with
`doc_type`, visible `fields`, `is_tampered` and `tamper_type`. This studies controlled
synthetic content edits; it does not determine legal authenticity.

1. Generate document fields and render synthetic forms with Pillow. ID fields
   include name, date of birth, ID number, address and nationality. Invoice fields
   include vendor, number, date, amount, currency and buyer. Bank statements include
   account holder/number, period and opening/closing balances.
2. Apply font replacement, field replacement or copy-move edits. Save changed-pixel
   masks as dataset evidence; the model does not predict those masks.
3. Create clean/degraded views. Blur, dimming and JPEG compression never change the
   manipulation label. Isolate document sources before making variants; hold out
   two of four layouts for unseen-layout tests.
4. Store JSONL examples, prompts and targets alongside frozen configuration and
   dataset hashes. The joint pilot has 96 training sources, 24 validation sources,
   and 12 sources in each seen/unseen test family, with four paired test views.
5. Encode both the image and chat text with the Qwen processor. Supervise assistant
   answer tokens only, preserving image tokens and rejecting sequence overflow.
6. Train attention LoRA adapters. First run a 12-example learning diagnostic; full
   training is blocked unless field, schema and classification requirements pass.
   Full-run checkpoint selection uses validation loss.
7. Compare zero-shot Qwen, joint LoRA and an extraction-only training ablation.
   Save raw predictions, schemas, field scores, classification/FPR/coverage,
   edit-type and complete-document scores, latency, GPU memory and failures.
8. Run actual image inference with `scripts/predict.py`; save reports/checkpoints
   and provenance in Drive. A polished interactive/hosted demo is not implemented.

A separate extraction-first track narrows the task to four invoice fields. It was
used to validate the multimodal training/inference pipeline before joint learning.

## What is verified

- 39 local tests passed, including image-aware tiny-Qwen adapter gradients,
  optimizer updates and save/reload equivalence. These check code behavior, not
  pretrained model quality.
- On a T4, the two-epoch extraction diagnostic reproduced all fields exactly on
  its 16 training invoices. This is memorization evidence, not held-out accuracy.
- The extraction zero-shot baseline evaluated 256 images / 128 paired sources.
  Field exact match was 96.875% on seen clean invoices and 100% on the other three
  views; JSON/schema validity was 100%. Four clean failures contain null fields.
- The four-epoch joint diagnostic had perfect extraction/schema/type results on
  12 training examples, but only 50% tamper accuracy, F1 0.625 and FPR 5/6.
  Gradients were nonzero; the gate correctly stopped full training.
- A fresh 16-epoch diagnostic changed only diagnostic duration and run directory.
  All source-image/mask hashes matched the prior run. It was interrupted during
  epoch four at the user's request, without a completed evaluation/checkpoint.
- Completed and interrupted-run bundles were saved to Drive and checksum-verified.
  See `GPU_RUN_LOG.md` for exact measurements and artifact checksums.

## Technical decisions

| Decision | Reason and tradeoff |
|---|---|
| Python, PyTorch, Transformers and PEFT | One model/training stack for local checks and Colab execution. |
| Qwen2-VL-2B-Instruct | An image-and-text model small enough for the observed T4 workflow; avoids training a VLM from scratch. |
| Attention LoRA, rank 16 / alpha 32 | Trains 4,358,144 parameters, about 0.197% of the model; cheaper than full fine-tuning, with less adaptation capacity. |
| T4 mixed precision, batch 1, accumulation 4 | Fits the experiment's memory budget; uses FP16 where BF16 is unsupported. |
| Gradient checkpointing | Reduces activation memory at the cost of extra computation. |
| Images plus assistant-only loss | Ensures visual input reaches training while excluding prompt/padding tokens from supervised loss. |
| JSON output, strict schemas and raw-response retention | Makes structure and errors measurable; malformed/missing answers remain failures. |
| Synthetic data first | Gives controlled labels and edit histories, but limits realism and transfer claims. |
| Source isolation, layout holdouts and paired views | Reduces leakage and separates capture/layout conditions; paired views are not independent samples. |
| Separate capture degradation from content edits | Prevents training the model to equate poor image quality with manipulation. |
| Learning gate before scaling | Revealed that strong extraction and low aggregate loss can conceal classification failure. |
| Validation-selected checkpoints and matched ablation budgets | Keeps model selection away from test scores and supports comparison of training objectives. |
| No confidence/rationale targets | Avoids presenting arbitrary synthetic confidence or memorized explanations as calibrated evidence. |
| YAML, hashes, package/source and font provenance | Makes runs auditable; rendering can differ across machines even when field targets match. |
| Git for source; Drive for run artifacts | Keeps generated data, weights and large files out of repository history. |

## Remaining work

1. Diagnose joint classification learning and pass the training-only gate in a fresh
   run. The interrupted v5 directory must not be reused as a completed run.
2. Complete zero-shot versus validation-selected joint LoRA held-out evaluation.
3. Run the extraction-only ablation; v6 removes the lingering system instruction to identify edits.
4. Analyze at least five joint failure cases and write the final comparison/report.
5. Demonstrate actual predictions from the final checkpoint in a user-facing flow.
6. Harden the benchmark with more varied templates and benign lookalikes. The
   extraction baseline is near ceiling, so these fixtures alone cannot support a
   strong improvement claim. Real-document evaluation is additional work before
   making real-world generalization claims.

No hosted service, production KYC integration, calibrated confidence, real-document
accuracy or proven fraud-detection capability is claimed.

## Repository continuation: v6

V6 adds optional task-balanced causal loss, checks exact target-token alignment,
logs extraction/structure and classification loss separately, and uses the same
objective for validation. Classification weighting is disabled in the extraction
ablation, which now uses a neutral system prompt. The v5 configuration is retained
in `configs/joint_diagnostic_16epoch.yaml`; v4/v5 artifacts are not overwritten.

The batch runner handles stages, interruption cleanup, per-stage backups, failure
status and an actual held-out prediction demo. It requires no repeated browser
monitoring. Local tests do not establish that this objective improves GPU accuracy.
