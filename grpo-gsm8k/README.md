# grpo-gsm8k

GRPO implemented from scratch and trained on GSM8K with `Qwen/Qwen2.5-1.5B-Instruct` and LoRA (`r=32`, `alpha=64`).

## setup

single model in memory (no separate frozen reference copy, `disable_adapter()` is used if `beta > 0`), `G=8` rollouts per prompt, `batch_size=6`, `micro_batch_size=2`, `lr=1e-5` with 20 warmup steps, `beta=0.0`, `inner_epochs=1`, `max_prompt_len=256`, `max_response_len=256`, 400 steps on seed 0.

advantages are group mean-centered and divided by group std (`(r - mean) / (std + 1e-6)`), and the loss is averaged per sequence (`masked_mean` over valid completion tokens).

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
| checkpoint_step_100 | 0.7080 | 0.0203 | +0.2380 | significant |
| checkpoint_final (step 400) | 0.6960 | 0.0206 | +0.2260 | significant |

training reward went from 0.4633 (first 50 steps) to 0.8192 (last 50 steps), and pass@8 went from 0.8130 to 0.9492. wall clock was 4h 37m with 0 OOM skips.

## notes

completion length compressed by 38.7% over the run (221.5 tokens in the first 50 steps down to 135.7 in the last 50, dipping as low as 102 around step 375). mean grad norm was 0.2461 (highest of the GRPO-family runs coz std normalization inflates small-variance advantages). it also hit 10 fully-dead steps (`dead_groups = 1.0`, `grad_norm = 0.000`), mostly in the second half of training as the model started getting whole groups right.
