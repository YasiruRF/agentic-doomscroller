# Local models

Model weights live here and are git-ignored (`llm/*/`).

## laya-multilingual (System 1, work in progress)

`convaiinnovations/laya-multilingual` — an mmBERT-base encoder with an RL decision head that picks an
action or **escalates**. The plan is to use it as a fast pre-filter in `app/system1.py`: obvious reels
(ads, repeats) are skipped in milliseconds and only interesting ones go to the LLM ("System 2").

Status: weights present, loader not written yet. Needs optional deps:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers
```

Then set `SYSTEM1_ENABLED=true` and implement `System1.prefilter` (see the TODO there).
