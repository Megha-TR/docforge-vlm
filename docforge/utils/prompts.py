from __future__ import annotations

FIELD_SCHEMA = {
    "id_card": ["full_name", "dob", "id_number", "address", "nationality"],
    "invoice": ["vendor", "invoice_id", "date", "total_amount", "currency", "buyer"],
    "bank_statement": ["account_holder", "account_number", "statement_period", "opening_balance", "closing_balance"],
}

SYSTEM_PROMPT = (
    "You are DocForge, a document intelligence model for identity and financial documents. "
    "Given a document image, extract structured fields and assess whether the image is tampered. "
    "Respond with ONLY valid JSON matching the required schema. Do not invent fields that are not visible."
)

USER_PROMPT = (
    "Analyze this document image.\n"
    "Return JSON with keys:\n"
    "- doc_type: one of [id_card, invoice, bank_statement]\n"
    "- fields: object with the exact keys for the detected document type:\n"
    "  id_card: full_name, dob, id_number, address, nationality\n"
    "  invoice: vendor, invoice_id, date, total_amount, currency, buyer\n"
    "  bank_statement: account_holder, account_number, statement_period, opening_balance, closing_balance\n"
    "  Values must be visible strings, or null if unreadable.\n"
    "- is_tampered: boolean\n"
    "- tamper_type: one of [none, font_swap, field_paste, jpeg_recompress, copy_move, glare_blur, unknown], "
    "or multiple manipulation types joined with +\n"
    "- confidence: float in [0, 1]\n"
    "- rationale: short string explaining the authenticity decision\n"
)


def format_target(sample: dict) -> str:
    """Serialize ground-truth as the model training target JSON string."""
    import json

    payload = {
        "doc_type": sample["doc_type"],
        "fields": sample["fields"],
        "is_tampered": bool(sample["is_tampered"]),
        "tamper_type": sample.get("tamper_type") or "none",
        "confidence": float(sample.get("confidence", 1.0)),
        "rationale": sample.get("rationale", ""),
    }
    return json.dumps(payload, ensure_ascii=False)
