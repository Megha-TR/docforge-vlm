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
processor, adapter, raw predictions and logs. Its Google Drive copy was verified
against the runtime file using SHA-256:
`9119c5184ea545efb05d30cbc8bcacca15bb1c6d6995207016a9dd4a20c36570`.
This repository does not include model weights or generated datasets.

## Completed zero-shot extraction baseline

The same T4/source/configuration completed all four held-out evaluation views
(64 images each, 128 distinct sources across paired clean/degraded conditions).
Every output parsed as JSON and passed the schema check.

| View | Field exact | Document exact | Mean seconds/image |
|---|---:|---:|---:|
| Seen clean | 0.96875 | 0.9375 | 4.86495 |
| Seen degraded | 1.0 | 1.0 | 5.27212 |
| Unseen clean | 1.0 | 1.0 | 5.32455 |
| Unseen degraded | 1.0 | 1.0 | 5.31180 |

The four clean failure IDs were `test-00009-clean`, `test-00015-clean`,
`test-00029-clean`, and `test-00063-clean`. The run preserves their raw responses.
The near-ceiling baseline means these synthetic invoice fixtures provide little
room to demonstrate a fine-tuning gain. Better performance on degraded views in
this small paired dataset is an observation, not a general robustness claim.
No LoRA improvement has been measured yet.

The complementary `docforge-extraction-baseline-results.zip` (15,809 bytes) contains
the baseline predictions/metrics/provenance, report, failures and log. Its Drive copy
was also checksum-verified:
`6c4ec7a059d8fe25c68afdbe145d7044b6f345363ebca15eec7bcd57488114e8`.
The baseline metrics and four raw failures were additionally copied from Colab's
visible file editor into a local ignored run folder. The two archives together
preserve the completed extraction evidence.

## Joint diagnostic: four epochs failed

Source `5b4129f`, run `outputs/joint-pilot-v4`, Tesla T4, 12 training examples,
four epochs / 12 optimizer updates. JSON, schema, document type and fields were
all perfect on these training examples. Manipulation detection was not:

- Tamper accuracy: 0.5; precision: 0.5; recall: 0.83333; F1: 0.625.
- Confusion counts: TP=5, FP=5, FN=1, TN=1; FPR=5/6, coverage=1.
- Edit-type accuracy and complete joint-document exact match: 4/12.
- Mean generation latency: approximately 9.61 seconds/image.
- Final training-batch loss: approximately 0.01245. Gradient norms were nonzero
  at every update (approximately 0.129–0.567 before clipping).
- The required learning gate failed. Full training and held-out joint evaluation
  did not start; perfect field extraction did not conceal classification failure.

The failed run, checkpoint, predictions, logs, and rendering/font provenance were
saved as `docforge-joint-pilot-v4.zip` (28,209,222 bytes), with verified Drive SHA-256
`a8666ec587ff99734414c00cb1d0c6514b4fb7ac6f7fa4918cd052aa2b6ea784`.
Its configuration is retained as `configs/joint_diagnostic_4epoch.yaml`.

The next predeclared diagnostic uses a fresh `outputs/joint-pilot-v5` directory and
16 overfit epochs instead of four. Everything else, including the two-epoch full
training/ablation budget, remains unchanged. This tests insufficient optimization
budget as a hypothesis; success is not assumed. No joint test scores were inspected
to make this change. Cross-machine rendering fingerprints differed despite matching
field targets, so the actual Colab images were reviewed and font provenance saved.

## Pending

Work was paused at the user's request on 19 December 2026. The v5 diagnostic was
interrupted during epoch four of 16, before its final checkpoint/evaluation. No
passing v5 gate or resumable optimizer state is claimed. A process check confirmed
that no DocForge training process remained. Its data, configuration, rendering
provenance, partial training history and logs were saved in Drive as
`docforge-joint-pilot-v5-interrupted.zip` (8,215,501 bytes), checksum-verified as
`99085282323bd3195a107216afee8bd72c10576716e17c3b74ebad265107b856`.
Preserve this run; restarting training requires a fresh output directory/config.

The extraction LoRA comparison, full extraction training, and the corrected
joint-task GPU pilot/ablation remain separate stages. A successful extraction
memorization check is not evidence of manipulation detection or real-world fraud
performance. The corrected joint workflow is documented in `JOINT_EXPERIMENT.md`.

## V6 continuation — GPU results unmeasured

A fresh `outputs/joint-pilot-v6` configuration adds equal task-mean loss weighting
for classification, removes the classification instruction from the extraction-only
system prompt, and adds processor preflight plus a batch runner with verified
backups and interruption cleanup. All generated image and mask hashes match the
local v5 dataset; labels/layouts are unchanged. Historical v4/v5 observations above
remain separate. No v6 training result, passing gate or improved accuracy is claimed.

## V6 observed result and V7 follow-up

Source `4c85e4770cbaac639ae9532de8f7efd7b1dbd3b6`, Tesla T4,
12 diagnostic examples, 16 epochs, 48 optimizer updates. Real Qwen processor
alignment passed for all 96 training and 24 validation examples. JSON/schema,
document type and field exact match were 1.0. Tamper accuracy was 8/12,
precision 1.0, recall 2/6, F1 0.5, FPR 0; confusion TP=2 FP=0 FN=4 TN=6.
Edit-type and joint document accuracy were 7/12; coverage 1.0. Mean inference
latency was 9.5561 seconds/image. The gate failed and downstream stages did not run.

Missed positives were train-00004 (field_paste), 00005 (copy_move),
00009 (field_paste), 00011 (font_swap). Train-00010 was detected as altered but
called field_paste instead of copy_move. All six clean examples were correct.
Classification loss remained materially above extraction/structure loss, with
nonzero gradients; these observations suggest underfitting, not a proven cause.

The failed run and adapter were checksum-verified in Drive as
`joint-pilot-v6-93a02104.zip`, SHA-256
`b96e307cce0947dd77ea465790e320cd7c17cb18d6b1a946908bc8b61483e0bf`.

V7 uses `configs/joint_update_frequency.yaml`: gradient accumulation changes
from 4 to 1, giving 192 diagnostic updates instead of 48, with the same images,
targets, 16 epochs, peak learning rate, and task loss. Effective batch size changes
from 4 to 1; the cosine schedule spans the new step count. This is a hypothesis,
not a demonstrated improvement. Full joint and extraction-only training share
the new update frequency. Pass criteria remain unchanged.

## V7 observed result

Source `8169a085ace56e80b78395d09d1a5c1b954cc624`, T4, 192 updates,
16 epochs on the same 12 diagnostic images. Field/schema/document type scores
remained 1.0. Tamper accuracy and type accuracy were .5, recall/precision/F1 0,
FPR 0, coverage 1.0; TP=0 FP=0 FN=6 TN=6. The extra-update hypothesis did not
repair learning. Mean latency 9.5629 seconds/image. Gate failed; no downstream
comparison or ablation ran. Drive backup `joint-pilot-v7-62702b1f.zip` verified as
`6e285a7011d3df908d3f858c944cb4bc69854a5fb612f5ed305e7c31d2d46039`.

The user then authorized a reduced goal: obvious document issues and consistency
checking, rather than inferring authenticity. See DOCUMENT_ISSUES.md.

## Fixed visual issue evaluation

The reduced-scope zero-shot evaluation completed on 72 images / 36 paired sources
with three document types, four layouts and benign styling controls. Strict JSON
coverage was zero because all outputs were fenced. Separate disclosed CPU
rescoring removed only the outer Markdown fence: every category was none,
TP=0 FP=0 FN=36 TN=36, accuracy .5, recall 0, normalized coverage 1.0.
No category passed the fixed screen. See VISUAL_ISSUE_RESULTS.md and its complete
machine-readable companion for raw predictions, hashes and failure analysis.
The checksum-verified rescored Drive bundle is
`consistency-validation-v1-rescored-evaluation.zip`, SHA-256
`93c1d5f22a8fc1b16224c9f91c7009383a24694d70971874a37c76599e397424`.
