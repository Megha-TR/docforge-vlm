# Original joint task: corrected synthetic pilot

Goal: extract document fields and detect synthetic content manipulation on ID cards,
invoices and bank statements. This restores the original joint research task after
the extraction pipeline diagnostic. It is not a production KYC/fraud system.

## Task and labels

The joint target contains only `doc_type`, `fields`, `is_tampered`, and `tamper_type`.
There is no invented confidence target or templated rationale to memorize.

Content edits are font replacement, rectangular field replacement, and copying a
readable field region into another part of the image. Replacement values are drawn
from the same synthetic field generator as ordinary values. Every positive must
change pixels. Masks describe those edits before capture degradation; no fraud
localization accuracy is claimed and the model is not trained to output masks.

Blur, dimming, and JPEG compression are **benign capture conditions**. They never
change the content-manipulation label. Training/validation include degraded positive
and negative examples. Severe occlusion and unreadable-field annotations are not
part of this moderate-degradation pilot.

Four layout families are available. Training/validation use 0/1; unseen tests use
2/3. Sources are split before creating variants. Clean/noisy views share their
sources. Unseen/adversarial views also share sources: the adversarial view stacks
content operators on positive examples and degrades both labels. Those views are
paired conditions, not independent statistical samples. A content-edit history is
not an assertion that a model can uniquely identify every operation from pixels.

## Run

Use the same model environment as the extraction experiment. Run from the repo root:

```bash
python scripts/joint_experiment.py prepare
python scripts/joint_experiment.py check
# Inspect images, fields, and masks first.
python scripts/joint_experiment.py overfit
python scripts/joint_experiment.py baseline
python scripts/joint_experiment.py train-joint
python scripts/joint_experiment.py eval-joint
python scripts/joint_experiment.py train-extraction
python scripts/joint_experiment.py eval-extraction
python scripts/joint_experiment.py report
```

Every stage accepts `--config`. The fixed initial budget is 96 training sources,
24 validation sources, and 12 test sources per layout family. This is a pilot with
small per-class test support. Scale in a new, predeclared run after debugging;
do not tune on the test set or present pilot scores as deployment evidence.

The joint learning diagnostic uses the first 12 clean training sources (three
kinds, both labels, both training layouts). It must reach at least 95% field exact
match, perfect schema validity, and perfect classification accuracy before full
training or the matched ablation can start. If it fails, inspect actual raw outputs
and gradients and revise the next experiment; passing extraction alone does not
establish that manipulation detection learns.

The initial four-epoch diagnostic failed classification despite perfect extraction.
Its checkpoint and configuration are preserved. The v5 extension to 16 epochs was interrupted without a completed evaluation.
The fresh v6 run keeps the 16-epoch diagnostic and two-epoch full training budget,
but introduces task-balanced loss and a neutral extraction-only system prompt.
Neither improvement in GPU accuracy nor completion of the joint task is assumed.

The extraction-only ablation uses the **same images, seed, LoRA targets, epochs,
batch sizes, and validation selection**, with classification removed from prompts
and targets. Compare field metrics against the joint model to measure task
interference. Do not invent a manipulation score for that ablation.

## Evidence

Each run saves frozen configuration, package/source provenance, dataset hashes,
checkpoints, loss/gradient history, raw predictions, failure cases and a report.
Epoch selection uses validation loss only. Missing/malformed predictions remain
errors. Classification accuracy counts abstentions as errors; interpret FPR and
F1 alongside prediction coverage. Extraction is averaged over documents, then
fields within each document, with the established field aliases and case/space
normalization. Schema validity still requires the exact keys.

The report rejects mismatched datasets/configurations or base-model revisions.
Pending cells are unmeasured. Original saved notebook outputs are historical and
must not be mixed with this generated data.

## Demo after a checkpoint exists

```bash
python scripts/predict.py --task joint --checkpoint outputs/joint-pilot-v6/adapter_joint/best --image path/to/document.png
```

For the completed extraction diagnostic checkpoint, use `--task extraction` and
`outputs/extraction-gpu-2epoch/overfit_adapter`. That adapter was trained on just
16 synthetic invoices; its successful diagnostic is not a real-document accuracy
claim. The demo prints actual model JSON or exposes the raw malformed response.

Further work after this pilot: larger template/source holdouts, benign lookalikes,
operator holdouts, real-document evaluation under dataset terms, and independent
calibration if confidence is later added. Synthetic edit detection is not equivalent
to deciding whether a document is legally authentic.

## V6 objective and batch execution

The classification values are a small fraction of the JSON answer. V6 separately
averages extraction/structure token loss and classification-value token loss, then
combines them as `(extraction_mean + w * classification_mean) / (1 + w)`, with `w=1`.
This is a hypothesis to test after the observed classification failure. Both task
losses are logged. Validation checkpoint selection uses the same configured loss.
The extraction-only ablation disables classification weighting and removes the
edit-identification instruction from its system prompt as well as its output.

Fast-tokenizer offsets must exactly match actual assistant tokens; otherwise the
run fails rather than weighting the wrong tokens. A processor-only preflight checks
all training/validation examples before loading model weights for the diagnostic.

After preparing and visually inspecting the dataset, run once:

```bash
python scripts/run_joint_pipeline.py --prepared --backup-dir /path/to/backups
```

Omit `--prepared` only for an entirely fresh run directory. The runner performs
prepare/check/preflight/overfit, baseline, joint training/evaluation, extraction
ablation training/evaluation, report and actual prediction on the first clean
held-out image. It never skips a failed gate. Each stage has a log, status record
and checksum-verified ZIP backup. A run-specific archive is updated through a
verified temporary copy; a failed copy preserves the previous archive. Interruptions
terminate the active subprocess and back up available artifacts. Interrupted model
weights/optimizer state are not claimed resumable. Existing training artifacts
require a fresh run directory rather than automatic reuse.

In Colab, mount Drive once and run the pipeline cell. This executes without an
assistant watching the browser. Backups in runtime-only storage must be downloaded
before disconnecting. A final notebook cell displays the actual saved demo output.
