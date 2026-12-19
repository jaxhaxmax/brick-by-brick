# dapo-gsm8k

DAPO-style dynamic sampling built on top of the Dr.GRPO pipeline and trained on GSM8K with `Qwen/Qwen2.5-1.5B-Instruct` and LoRA (`r=32`, `alpha=64`).

## what changed from Dr.GRPO

in the non-dynamic baselines, once the model gets decent, 65% to 68% of groups in the second half of training come back all-correct (zero variance, zero advantage), and entire steps end up with `grad_norm = 0.000`.

here `collect_live()` keeps rolling out prompts (up to `max_rounds = 8`) and filtering out dead groups (`std <= 1e-6`) until we have a full `batch_size = 6` of live groups to take an optimizer step on. we still log the unfiltered pool stats (`reward`, `solve_any`, `dead_groups`, `gen_len`) so the curves stay comparable to the baselines. `max_steps` is set to 250 coz dynamic sampling burns ~15 to 17 prompts per step late in training (~4750 prompts total, under one pass of GSM8K).

## run it

```bash
python train.py
python eval.py
```

## results

evaluated on 500 GSM8K test examples (`EVAL_LIMIT=500`):

| checkpoint | accuracy | +/- SE | delta vs base | verdict |
|---|---|---|---|---|
| base | 0.4700 | 0.0223 | | |
| checkpoint_step_100 | 0.6380 | 0.0215 | +0.1680 | significant |
| checkpoint_step_200 | 0.7160 | 0.0202 | +0.2460 | significant |
| checkpoint_final (step 250) | 0.7000 | 0.0205 | +0.2300 | significant |

pool training reward went from 0.4837 (first 50 steps) to 0.7889 (last 50 steps), and wall clock was ~5.3h with 0 OOM skips.

## notes

the real headline here isn't eval accuracy (all four GRPO-family runs sit within noise around 0.70 to 0.73), it's wasted steps:

| policy | wasted steps (`dead=1.0`, `gn=0.0`) | eval@500 |
|---|---|---|
| DAPO | 0 / 250 | 0.700 |
| GRPO | 10 / 400 | 0.696 |
| RLOO | 18 / 400 | 0.728 |
| Dr.GRPO | 22 / 400 | 0.720 |

the two strongest baselines wasted the most steps coz the better the policy gets, the more groups come back all-correct and die. dynamic sampling dropped wasted steps to 0, and you can actually see it in `grad_norm` too (climbing from 0.106 early to ~0.23 to 0.25 late while `ratio` stays pinned at 1.0, coz every group in the batch now carries real gradient signal).
