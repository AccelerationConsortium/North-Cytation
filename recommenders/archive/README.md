# Recommender Archive

Archived 2026-12-02: recommenders no live workflow imports. Only scripts in
`workflows/archive/` use them (their imports still say `recommenders.<name>`; change to
`recommenders.archive.<name>` if restoring one).

- `color_matching_optimizer.py`: used by `workflows/archive/color_matching.py`; replaced by
  `color_matching_bo_recommender.py`.
- `llm_optimizer.py`: used by the old calibration scripts in
  `workflows/archive/old_workflows/old_calibration/`.
