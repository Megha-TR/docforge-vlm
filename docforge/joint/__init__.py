"""Joint document extraction and synthetic content-edit detection."""
from docforge.utils.prompts import FIELD_SCHEMA

SYSTEM_PROMPT = 'Read the document and identify synthetic content edits. Return only the requested JSON. Do not guess unreadable text.'
EXTRACTION_SYSTEM_PROMPT = 'Read the document. Return only the requested JSON. Do not guess unreadable text.'
USER_PROMPT = (
    'Return exactly {"doc_type":string,"fields":object,"is_tampered":boolean,"tamper_type":string}. '
    'doc_type is id_card, invoice, or bank_statement. Copy visible field values using these exact keys: '
    + '; '.join(f'{kind}: {", ".join(keys)}' for kind, keys in FIELD_SCHEMA.items()) + '. '
    'Use null for unreadable fields. is_tampered means visible content manipulation, not ordinary capture degradation. '
    'tamper_type is none, font_swap, field_paste, copy_move, or multiple types joined with +. '
    'Blur, dim lighting, and JPEG compression alone are not content manipulation. '
    'Do not add confidence or explanations.'
)
EXTRACTION_PROMPT = USER_PROMPT.split('is_tampered means')[0].replace(
    '{"doc_type":string,"fields":object,"is_tampered":boolean,"tamper_type":string}',
    '{"doc_type":string,"fields":object}') + 'Return doc_type and fields only; do not assess manipulation.'
