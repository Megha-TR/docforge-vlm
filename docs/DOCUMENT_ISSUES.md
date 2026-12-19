# Achievable scope: document issue checking

The current goal is to extract document values and flag obvious visible issues
or internal contradictions, with evidence. It does not infer whether a document
was edited, whether an edit was malicious, or whether a document is authentic.
The historical joint tamper model remains available as an unsuccessful experiment.
V7 completed 192 updates but predicted all 12 diagnostic documents clean:
field exact match 1.0, tamper accuracy .5, recall 0. Its gate stopped downstream work.

## Implemented deterministic checks

- Invoice: subtotal + tax versus total_amount.
- Bank statement: opening_balance + credits - debits versus closing_balance.
- Date range: start_date must not follow end_date.

Each check returns observed values, expected values when relevant, and pass,
issue, or not_checked. Missing/unreadable operands are not_checked. Unsupported
documents or incomplete checks yield needs_review rather than a clean verdict.
Numbers must use dot decimals and optional comma thousands; dates must be ISO
YYYY-MM-DD. Currency conversion, discounts, refunds, and document-specific invoice
rules are outside this initial subtotal-plus-tax contract. Do not apply it unless
these fields represent the document's complete total formula.

Input is a JSON object containing doc_type and fields. These values can come from
Qwen extraction or manual transcription; rule correctness does not establish OCR
correctness. Existing extraction prompts do not request all these new operands.
The CLI takes explicit supplied fields; automatic extraction of these additional
operands and end-to-end image-to-arithmetic accuracy remain future work.

```bash
python scripts/check_document.py --fields extracted-fields.json --output checks.json
```

Example input:
```json
{"doc_type":"invoice","fields":{"subtotal":"100.00","tax":"10.00","total_amount":"150.00"}}
```

The result flags invoice_total_mismatch with expected 110.00 and observed 150.00.
A mismatch is evidence of inconsistent supplied values, not proof of tampering.

## Experimental visual checking

Qwen receives a short classification-only prompt for a duplicated field value in
an empty area, an unusually large field value, or a conspicuous background patch.
It returns issue_type plus a brief visible observation. It can return uncertain;
invalid or incomplete responses are also uncertain. Model-written observations
still require verification and are not independently grounded region annotations.
No failed tamper adapter is reused.

```bash
python scripts/check_document.py --image document.png --output visual-check.json
python scripts/consistency_experiment.py prepare
# Inspect the generated images before GPU evaluation.
python scripts/consistency_experiment.py evaluate
```

The initial zero-shot feasibility set contains 12 synthetic invoice images from
6 clean/altered pairs: two sources for each issue type. Pairs share field values,
so they are not 12 independent sources. Raw outputs, exact prompts, model revision,
source/package information, image hashes, coverage, category accuracy and detection
confusion counts are saved. Abstentions lower accuracy; they never count as clean.
This small designed set is not a held-out generalization benchmark. No visual
performance is claimed before measured results exist.

## Completion criteria for this reduced scope

The rules must detect known contradictions and handle missing data safely; their
CPU tests currently cover these behaviors. Visual feasibility must be measured
before deciding whether to retain those categories. A subsequent independent set
must include benign formatting variations and unseen layouts. The final demo must
use actual image predictions and clearly distinguish model observations from
deterministic checks on supplied fields. The old comparison/ablation plan is
superseded for this reduced scope, not silently counted as completed.

## Fixed broader evaluation protocol

Before inspecting any model predictions, validation-v1 was defined as 72 images
from 36 paired sources: three document types, four layouts, and three issue
families. Clean controls include consistently bold values and consistently colored
value backgrounds as legitimate design choices. Image order is deterministically
shuffled. Labels and source identifiers are never included in the model prompt.

```bash
python scripts/consistency_experiment.py prepare-validation --run-dir outputs/consistency-validation-v1
python scripts/consistency_experiment.py evaluate --run-dir outputs/consistency-validation-v1
```

The fixed decision rule retains an issue family for further validation only if
at least 10/12 positive images receive the exact category and at least 10/12 paired
clean controls receive none. Abstentions count as errors. This is an initial
screening threshold, not a reliability guarantee; 12 examples per class provide
limited statistical support. Report overall/category accuracy, false alarms,
misses, coverage, and breakdowns by document type, benign styling and issue family.
Do not revise the prompt using this evaluation set. Further revisions require a
fresh evaluation set. Even a perfect result here would require independent
real-document validation: these examples still share the same synthetic renderer.

## Observed outcome

The fixed 72-image test completed on T4. After a disclosed formatting-only
normalization, Qwen predicted none on every image. All three issue families failed
the preset screen, each with 0/12 positives detected. The original strict JSON
coverage was zero because every response used Markdown fences; those scores and
raw responses remain preserved alongside the normalized scores. See
[the measured result and failure analysis](VISUAL_ISSUE_RESULTS.md).

The visual CLI remains experimental and must not be presented as a successful
detector. This result supports rejecting this exact zero-shot setup; it does not
prove that all Qwen variants, crops, or supervised visual approaches cannot work.
The deterministic rules are a separate working component on supplied fields.
