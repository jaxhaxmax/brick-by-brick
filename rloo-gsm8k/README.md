# rloo-gsm8k

RLOO (Reinforce Leave-One-Out) implemented from scratch and trained on GSM8K with `Qwen/Qwen2.5-1.5B-Instruct` and LoRA (`r=32`, `alpha=64`).

## what changed from GRPO

instead of centering each rollout against the full group mean (which includes the rollout itself) and dividing by std, RLOO uses a leave-one-out baseline:

```python
baseline = (group_sum - grouped) / (G - 1)
advantages = grouped - baseline
```

so a sample never sits inside its own baseline, keeping the advantage estimate unbiased. loss still uses per-sequence `masked_mean`, and everything else (`G=8`, `batch_size=6`, `lr=1e-5`, `beta=0.0`, 400 steps, seed 0) is identical to `grpo-gsm8k`.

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
| checkpoint_step_100 | 0.6800 | 0.0209 | +0.2100 | significant |
| checkpoint_step_200 | 0.7480 | 0.0194 | +0.2780 | significant |
| checkpoint_step_300 | 0.7440 | 0.0195 | +0.2740 | significant |
| checkpoint_final (step 400) | 0.7280 | 0.0199 | +0.2580 | significant |

training reward went from 0.4646 (first 50 steps) to 0.8333 (last 50 steps), and pass@8 went from 0.8362 to 0.9694. wall clock was 4h 28m with 0 OOM skips.

## notes

RLOO quietly won on eval accuracy across the board (0.728 final, 0.748 best at step 200), though the gaps over GRPO and Dr.GRPO are still within single-seed noise (+/- 0.02 each, would need 3 seeds to call it for sure). it also peaked later than GRPO (step 200 vs step 100) and held its accuracy better instead of wobbling.

interestingly, even though RLOO kept per-sequence length normalization, it had the least length compression of the three baselines at 22.2% (221.1 tokens down to 171.9). mean grad norm was 0.1382, and it wasted 18 out of 400 steps on fully-dead batches (1 before step 200, 17 after).
