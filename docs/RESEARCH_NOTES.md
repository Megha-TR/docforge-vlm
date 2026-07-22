# DocForge-VLM — Research Notes

## Problem
Identity / KYC pipelines need models that (1) extract fields from document images and (2) notice when an image looks tampered. Clean benchmarks overstate performance; real inputs are blurry, recompressed, and adversarially edited.

## Related work (starter reading)
- Donut / OCR-free document understanding
- LayoutLM / LayoutLMv3
- Qwen2-VL technical report
- Image forgery: copy-move, splicing, JPEG ghosting
- PEFT / LoRA (Hu et al.)

## Hypotheses
1. LoRA SFT on joint JSON targets improves field F1 and tamper F1 vs zero-shot VLM.
2. Training with synthetic tampers transfers to stacked adversarial operators better than clean-only training.
3. Noisy capture augmentations reduce the clean→noisy performance drop.

## What “good” looks like for portfolio
- Clear zero-shot vs LoRA table
- At least one ablation
- 5 failure cases with before/after reasoning
- Honest limits (synthetic data ≠ production KYC)

## Stretch (after MVP)
- Mix real public datasets (FUNSD / SROIE) for extraction head
- Preference alignment (DPO) so model prefers “uncertain” over hallucinated fields
- Distill to smaller student for latency
