# Historical tamper experiments — archived

These experiments are retained for research provenance and are not the current
application workflow. No files or Drive artifacts were deleted.

- [Earlier project handoff and research scope](PROJECT_STATUS_BEFORE_REVIEW.md).
- [Original workflow snapshot](README_BEFORE_REVIEW.md).
- [Joint experiment design](../JOINT_EXPERIMENT.md): scripts/joint_experiment.py,
  scripts/run_joint_pipeline.py, notebooks/DocForge_Joint_Pilot.ipynb and related configs.
- [GPU run log](../GPU_RUN_LOG.md): v4 tamper accuracy 50%, v6 66.7%, v7 50%,
  all failed the learning gate. V5 was interrupted.
- [Fixed visual issue evaluation](../VISUAL_ISSUE_RESULTS.md) and
  [raw predictions](../VISUAL_ISSUE_RESULTS.json): 72 images, all predicted none;
  36 missed issues. Fenced-JSON rescoring is disclosed in the report.
- scripts/consistency_experiment.py and its classification-only prompts are
  experimental reproductions, not detectors used in the review app.

Existing adapter weights, generated images and runtime logs remain in the
previously verified Drive bundles under MyDrive/DocForge/runs. The main workflow
is now scripts/review_app.py, with extraction, reference comparisons and deterministic
consistency checks. Historical training entry points remain runnable only when
explicitly invoked; the review application never calls them.
