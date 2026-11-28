# DocForge repair and validation

## What the saved results actually show

The historical LoRA prediction files reviewed in the local interview workspace (not included in this repository) contain only 27 parseable JSON objects out of 80 clean examples, 35/80 noisy examples, and 35/80 adversarial examples under the repaired parser. No parsed prediction marks a document tampered. The older published metric of 100 percent JSON parsing was incorrect because the evaluator replaced parse failures with empty dictionaries. Successful JSON parsing also does not establish schema compliance or field accuracy.

The locally reviewed baseline outputs with the `(2)` suffix use human-readable keys such as `Name` and `Account Holder`. Exact-key scoring in the original version gave these no extraction credit. Existing local aliases are retained. Original gold files are absent locally, so corrected field scores cannot be established from these predictions alone. Never pair historical predictions with newly generated gold just because sample IDs match.

## Changes made

- Preserve parse failures, reject non-object output, validate core schema, expose prediction coverage and confusion counts, and treat missing positive predictions as false negatives. Report conditional F1 separately to prevent silent removal of hard examples.
- Score original raw text during offline evaluation and reject duplicate or unknown IDs. Missing predictions remain failures. Missing nullable fields no longer earn extraction credit.
- Use the same aspect-preserving processor and chat prompt during training and inference. Save and reload processor settings with the adapter. Supervise only assistant output including its chat end marker. Reject oversized sequences instead of removing image tokens or question text.
- Expand configured visual-module globs before PEFT and fail if any requested module matches nothing. A list entry containing `*` is not treated as a glob by PEFT itself.
- Select FP16 on GPUs without BF16 support, and use autocast and gradient scaling. Keep BF16 on supported hardware. GPU execution still needs verification.
- Step the optimizer on the final partial accumulation window, scale that window correctly, apply warmup before the first update, and save periodic checkpoints only at optimizer boundaries.
- Respect the configured tamper rate. The previous local training sampler emitted five tampered cases for every clean case when five operators were configured. Keep complete text within image margins; replace fields in their real locations with their labels; mark patch-covered targets unreadable instead of asking the model to recover invisible originals.
- Specify exact field keys in the model prompt. Permit combined manipulation types used by the adversarial generator.

## What these fixes do not establish

Zero tamper F1 is not fixed merely by fixing metrics. The old adapter requires retraining and evaluation. A 64-sample, one-epoch smoke run demonstrates execution, not a useful detector. Repeated malformed output can result from supervision problems, a short training run, data issues, or optimization instability; the saved output cannot establish a unique cause.

The synthetic task labels known image operations, not real identity fraud. Compression and glare can occur on authentic documents. Template diversity, benign compressed/glared negatives, real held-out documents, and leakage checks are needed before claiming real-world forgery detection. Marking overlapped field bands null is conservative synthetic supervision, not a pixel-level readability model.

## Recommended rerun sequence

1. Preserve the historical `output/` files and original notebook as evidence. Use `notebooks/DocForge_Repair_Validation.ipynb` for a new run. It can clone the `fix/docforge-training-evaluation` branch or use the patched source archive; it never resets an existing checkout.
2. Run `python -m pytest -q tests` on CPU. Then generate a new dataset into a new directory. Do not mix new gold with historical predictions.
3. On a CUDA GPU, run a 16-sample overfit experiment and inspect original output text, train loss, parse rate, field scores, and the tamper confusion counts on those same 16 samples. This is a pipeline check, not a test score.
4. If the model cannot fit those examples, inspect a decoded collated example, supervised labels, matched adapter modules, gradient updates, and image resolution before increasing the dataset.
5. When the check passes, run full training on fresh train/validation splits, select a checkpoint on validation, and evaluate once on fresh held-out clean/noisy/adversarial splits with matching saved gold. Compare against the base model with the same prompt and image processing.
6. Record run configuration, GPU, package versions, dataset hashes, checkpoint, and raw predictions. Report schema coverage alongside accuracy and all abstentions. Do not present smoke results as production quality.

## Local verification

CPU regression tests cover parsing failures, aliases, malformed schema, null targets, missing and duplicate IDs, answer-only labels, preserved image tensors, sequence overflow, LoRA target expansion, unsupported BF16 selection, configured class balance, and field rendering. No full Qwen model is cached and CUDA is unavailable on this machine; full model inference and training were not run here.

The repair passed 23 CPU regression tests again on 28 November 2026. GPU training and inference remain pending.
