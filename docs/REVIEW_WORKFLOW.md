# Document extraction and reference review

Qwen2-VL reads the current document image and generates structured JSON. The
review layer compares that JSON with user-supplied expected values and checks
internal consistency. Image extraction and comparison are separate operations.

## Reference comparison

Provide reference JSON containing a `fields` object. Only those keys are checked.
The extraction may be a direct document object or the saved `prediction` wrapper
produced by the inference script. A document type can be supplied with the JSON
or selected in the interface; conflicting types require correction.

```json
{"fields":{"full_name":"Asha Patel","id_number":"001234","dob":"01/02/1990"}}
```

For each reference key the result retains the reference value, extracted value,
comparison method and one of match, mismatch or unavailable.

- Names, dates and identifiers compare as text, ignoring outer whitespace only.
  Leading zeros and differing date formats remain visible differences; ambiguous
  date formats and identity aliases are not guessed.
- Monetary values compare numerically using Decimal. `1,000.00` and `1000` match.
  The supported format uses dot decimals with optional comma thousands grouping.
  Unsupported monetary formats require review.
- Missing, null or empty values are unavailable, never automatic matches.
- An empty reference object needs review. Without a reference, comparison is
  marked not_provided and consistency checks can still run.

A mismatch establishes a difference between the supplied values. Its cause may
require image review or reference correction; the result does not independently
establish authenticity or explain an editing history.

## Consistency checks

| Document/check | Required operands | Rule |
|---|---|---|
| Invoice total | subtotal, tax, total_amount | subtotal + tax equals total_amount within one cent. |
| Bank balance | opening_balance, credits, debits, closing_balance | opening + credits - debits equals closing within one cent. |
| Date range | start_date, end_date | Valid ISO YYYY-MM-DD start date must not follow end date. |

The invoice rule applies when subtotal and tax represent the complete formula;
additional discounts or adjustments require a corresponding rule extension.
Missing or unsupported operands produce not_checked. Correct arithmetic on an
incorrectly extracted value does not establish correct extraction.

The existing invoice adapter extracts four fields and may not supply arithmetic
operands. The base-mode extended prompt requests optional operands, using null
for absent or unreadable values. Its fresh interface GPU check is pending as
recorded in [verification](REVIEW_VERIFICATION.md).

## Interface behavior

Uploading an image never runs Qwen. **Extract and review** performs inference and
then comparison; **Compare saved JSON — no GPU** reviews supplied JSON using CPU
code. Replacing an image clears stale extraction/results while preserving reference
JSON. Inputs are temporarily locked during inference. No training is required for
each new image or revision.
