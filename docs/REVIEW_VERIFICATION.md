# Extraction review interface verification

Current entry points: scripts/review_app.py and notebooks/DocForge_Review.ipynb.
No training, scheduled GPU job or paid service is started by either entry point.

Verified locally on 19 December 2026:

- Full repository suite: 71 tests passed, including reference comparison and the
  Qwen extraction wiring with a controlled model response.
- Real running Gradio HTTP endpoint: matching invoice ID, changed amount,
  subtotal-plus-tax evidence and missing-value review returned expected results.
- Browser: image beside supplied JSON; expected 100.00 versus extracted 120.00
  displayed as a mismatch. The preview JSON was supplied manually for the UI test,
  not a fresh model prediction.
- Removing/replacing the image clears stale extraction and findings, preserves
  the reference, and does not invoke inference.
- Missing-image extraction reports an error and re-enables controls. Inputs are
  locked during inference to prevent stale results being attached to new inputs.

A fresh real-Qwen inference through this new interface remains unverified:
Colab explicitly refused GPU allocation due to usage limits. No compute was
purchased and no GPU training was run. The earlier measured extraction results
remain valid for their original configurations; they do not validate the new
extended extraction prompt. When free CUDA access returns, run the review
notebook, upload a labelled image and click Extract and review. Check both the
extracted values and reference/consistency results before calling that path fully
validated end to end.
