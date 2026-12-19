# GPU run observations — 19 December 2026

## Completed extraction diagnostic

Observed in the signed-in Colab session on a Tesla T4. The source checkout was
`7ca5b80` on `feat/extraction-first`; the run configuration is reproduced in
`configs/extraction_diagnostic.yaml` (called `extraction_gpu_2epoch.yaml` in the runtime). The notebook runner was adjusted to stream
subprocess logs. No pretrained model benchmark result was assumed from a unit test.

- Run directory: `outputs/extraction-gpu-2epoch`.
- Training: the first 16 clean invoice training sources, two epochs, eight optimizer
  updates, 4,358,144 trainable adapter parameters. This is a training-set diagnostic.
- Final observed training-batch loss: approximately 0.00318.
- Evaluation: 16/16 valid JSON, 16/16 schema-valid outputs, and 16/16 exact documents.
  All 64 field values matched their targets. Mean per-image evaluation time was
  approximately 7.09 seconds, including preprocessing/generation/decoding.
- Diagnostic gate: passed. No held-out accuracy or improvement over zero-shot is
  implied by these results.
- Dataset manifest SHA-256: `77ec8483694ed1165b3b33c132bcbc9508440afcc45ec0b176ae5f9461496829`.
- Adapter weights SHA-256: `cd5ad17debe48f69e7aa99f401d3e8cb5fac398fa78f00c05b589a5cc295d194`.

A preceding 30-epoch attempt was intentionally interrupted during epoch two to use
a shorter diagnostic budget. Its log was retained. The completed two-epoch run used
a fresh directory and fresh adapter; no interrupted weights were treated as final.

The generated `docforge-gpu-diagnostic.zip` is 42,051,558 bytes and contains the run,
processor, adapter, raw predictions and logs. Its presence in Colab was verified;
transfer through the embedded browser was not verified. Preserve it before ending
the runtime. This repository does not include model weights or generated datasets.

## Pending

Held-out extraction baseline/comparison, full extraction training, and the corrected
joint-task GPU pilot/ablation remain separate stages. A successful extraction
memorization check is not evidence of manipulation detection or real-world fraud
performance. The corrected joint workflow is documented in `JOINT_EXPERIMENT.md`.
