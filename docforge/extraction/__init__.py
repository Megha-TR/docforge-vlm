"""Extraction-first invoice experiment, separate from historical tamper labels."""

FIELDS = ('vendor', 'invoice_id', 'date', 'total_amount')
SYSTEM_PROMPT = (
    'Extract text from the document image. Return only the requested JSON. '
    'Do not guess unreadable values; use null for them.'
)
USER_PROMPT = (
    'Extract these four invoice fields: vendor, invoice_id, date, total_amount. '
    'Return exactly {"fields":{"vendor":string|null,"invoice_id":string|null,'
    '"date":string|null,"total_amount":string|null}}. '
    'Copy the visible values, including the date format and amount punctuation. '
    'Do not include currency symbols in total_amount. '
    'Do not assess authenticity or add explanations or confidence.'
)
