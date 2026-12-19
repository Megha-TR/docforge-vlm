# Fixed visual issue evaluation — 19 December 2026

**Decision: none of the three visual issue categories passed.** Do not describe
the current Qwen-only visual checker as working. The arithmetic/date rules remain
a separate tested component on supplied extracted fields.

Zero-shot Qwen2-VL-2B-Instruct ran on a Tesla T4. The source was `f6ef4f1`, model
revision `1860c46f12b7449d0f5b426a7474ab715342bc65`. The fixed set contained
72 images from 36 paired sources, three document types and four layouts. Clean
controls included consistent bold values and consistent colored backgrounds.
No labels, source names, or reference clean image were sent to Qwen. No adapters
were trained or reused; the prompt was not tuned against these results.

| Issue family | Exact positives | Clean controls accepted | Preset screen |
|---|---:|---:|---|
| Duplicated field | 0/12 | 12/12 | Failed |
| Font mismatch | 0/12 | 12/12 | Failed |
| Background patch | 0/12 | 12/12 | Failed |

Overall normalized accuracy was 50%, recall 0%, coverage 100%; TP=0, FP=0,
FN=36, TN=36. Every output category was none. Zero false alarms here reflects
never detecting an issue, not a useful detector.

## Output-format correction

All 72 raw responses contained JSON wrapped in Markdown fences. The initial
strict parser therefore produced 72 abstentions and zero accuracy/coverage.
After observing this integration issue, a separate CPU rescoring step accepted
only a single whole-response JSON fence, preserving the schema checks. No prompt,
image, label, or raw response changed. The original metrics and predictions were
retained; normalized results were written to separate files. Fenced normalization
did not repair detection. The rescoring source was `13866dc`.

## Representative failures

- `bank_statement-duplicate_field-layout-0-duplicate_field`: a closing balance
  was repeated in the empty footer; Qwen returned none and a generic description
  of a synthetic bank statement.
- `id_card-duplicate_field-layout-0-duplicate_field`: a date of birth was repeated
  below the regular field region; it was also described as having no obvious issue.
- `id_card-font_mismatch-layout-3-font_mismatch`: the date value was conspicuously
  enlarged relative to neighboring values; Qwen returned none.
- `bank_statement-font_mismatch-layout-1-font_mismatch`: an enlarged closing
  balance was missed despite the other values having a consistent smaller style.
- `bank_statement-background_patch-layout-2-background_patch`: a cyan closing
  balance region differed from the other yellow value regions; Qwen returned none.
- `invoice-background_patch-layout-0-background_patch`: an isolated bright yellow
  amount background was missed. Its response also inaccurately described the
  invoice as having a single line of text, illustrating unreliable evidence text.

These cases establish failure of this particular full-page, zero-shot
classification prompt at the configured 200704–401408 pixel budget. They do not
identify a unique cause, establish that Qwen is fundamentally incapable, or
validate a replacement model. Further prompt or model revisions require a fresh
evaluation set, with a small development set used for debugging first.

## Artifacts and limits

[Machine-readable results](VISUAL_ISSUE_RESULTS.json) preserve all raw responses,
labels, image hashes, strict/normalized scores and the frozen protocol. Runtime
image paths are provenance references; images and full environment information
are in the Drive bundle `consistency-validation-v1-rescored-evaluation.zip`,
checksum-verified as
`93c1d5f22a8fc1b16224c9f91c7009383a24694d70971874a37c76599e397424`.

The set is synthetic, paired, and shares one renderer. It is broader than the
original 12-image proposal, but it is not a real-document reliability study or
an independent-renderer benchmark. No authenticity or fraud claim is supported.
