"""Button-triggered image extraction and reference review; no training."""
import json
from docforge.review import document, review
from docforge.utils.prompts import FIELD_SCHEMA


class Extractor:
    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint
        self.model = self.processor = None

    def __call__(self, image, kind):
        if not image:
            raise ValueError('Upload a document image first.')
        if self.checkpoint and kind != 'invoice':
            raise ValueError('This extraction adapter supports invoices only.')
        if self.model is None:
            from docforge.extraction.experiment import require_cuda
            from docforge.models import load_base_model, load_lora_model, load_processor
            require_cuda()
            base = 'Qwen/Qwen2-VL-2B-Instruct'
            self.processor = load_processor(self.checkpoint or base)
            self.processor.image_processor.min_pixels = 200704
            self.processor.image_processor.max_pixels = 401408
            self.model = load_lora_model(base,self.checkpoint) if self.checkpoint else load_base_model(base,gradient_checkpointing=False)
            self.model.eval()
        from docforge.eval.harness import generate_one
        if self.checkpoint:
            from docforge.extraction import SYSTEM_PROMPT, USER_PROMPT
        else:
            SYSTEM_PROMPT = 'Read the document image. Return only JSON. Use null for absent or unreadable values.'
            keys = list(FIELD_SCHEMA[kind]) + {'invoice':['subtotal','tax'],
                'bank_statement':['credits','debits','start_date','end_date'],'id_card':[]}[kind]
            schema = json.dumps({'doc_type':kind,'fields':{key:None for key in keys}})
            USER_PROMPT = ('Extract visible values into this JSON structure: '+schema+'. '
                'Replace null with the visible text when readable. Do not calculate missing values. '
                'Use ISO YYYY-MM-DD only for start_date/end_date when unambiguous. '
                'Amounts use dot decimals without currency symbols. Do not assess authenticity.')
        raw = generate_one(self.model,self.processor,image,512,
                           row={'system_prompt':SYSTEM_PROMPT,'user_prompt':USER_PROMPT})
        return document(raw,kind)


def summary(result):
    comparison = result['reference_comparison']
    lines = []
    for item in comparison['comparisons']:
        if item['status'] != 'match':
            lines.append(f"{item['field']}: {item['status']} — reference {item['reference']!r}; extracted {item['extracted']!r}")
    if not lines:
        lines.append('All supplied reference values match.' if comparison['status']=='matches_reference' else
                     'No reference provided.' if comparison['status']=='not_provided' else 'No comparable reference values.')
    for check in result['consistency']['checks']:
        lines.append(f"{check['check']}: {check['status']}")
    return '\n'.join(lines)


def build_app(checkpoint=None, extractor=None):
    import gradio as gr
    extractor = extractor or Extractor(checkpoint)

    def check(text, expected, kind):
        try:
            result = review(text,json.loads(expected) if expected.strip() else None,kind)
            return result['extraction'],result['reference_comparison'],result['consistency'],summary(result)
        except (ValueError,TypeError) as error:
            raise gr.Error(str(error)) from error

    def extract(image, kind, expected):
        try:
            current = extractor(image,kind)
            text = json.dumps(current,indent=2)
            return (text,*check(text,expected,kind))
        except (ValueError,RuntimeError) as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(title='DocForge — document review',analytics_enabled=False) as app:
        gr.Markdown('# DocForge\nExtract document fields, compare expected values, and review consistency.')
        with gr.Row():
            with gr.Column():
                image = gr.Image(type='filepath',sources=['upload'],label='Document image',height=480)
                kind = gr.Dropdown(['invoice','id_card','bank_statement'],value='invoice',label='Document type')
                extract_button = gr.Button('Extract and review',variant='primary')
                gr.Markdown('Only this button runs Qwen inference. Uploading or changing inputs does not. No training is run.')
            with gr.Column():
                text = gr.Textbox(label='Extraction JSON (or paste a saved result)',lines=10)
                expected = gr.Textbox(label='Reference JSON — kept when replacing the image',lines=4,
                                      placeholder='{"fields":{"invoice_id":"INV-123","total_amount":"1000.00"}}')
                check_button = gr.Button('Compare saved JSON — no GPU')
                findings = gr.Textbox(label='Review findings',interactive=False,lines=5)
                parsed = gr.JSON(label='Reviewed extraction')
        with gr.Row():
            differences = gr.JSON(label='Reference comparison — both values retained')
            consistency = gr.JSON(label='Consistency checks')
        gr.Markdown('Saved JSON is supplied data: verify that it belongs to the image. '
                    'Missing values need review. Names, dates and IDs compare as text; supported amounts compare numerically.')
        outputs = [parsed,differences,consistency,findings]
        controls = [image,kind,text,expected,extract_button,check_button]
        # Freeze inputs during inference so an older response cannot be shown
        # alongside a replacement image or a changed reference.
        pending = extract_button.click(lambda: [gr.update(interactive=False) for _ in controls],
                                       outputs=controls,queue=False,api_name=False)
        completed = pending.then(extract,[image,kind,expected],[text,*outputs],
                                 concurrency_limit=1,api_name='extract_review')
        completed.then(lambda: [gr.update(interactive=True) for _ in controls],
                       outputs=controls,queue=False,api_name=False)
        check_button.click(check,[text,expected,kind],outputs,api_name='review_saved')
        image.change(lambda: ('',None,None,None,''),outputs=[text,*outputs],api_name=False)
        kind.change(lambda: ('',None,None,None,''),outputs=[text,*outputs],api_name=False)
        text.input(lambda: (None,None,None,''),outputs=outputs,api_name=False)
        expected.input(lambda: (None,None,None,''),outputs=outputs,api_name=False)
    return app
