# drgrpo-gsm8k

Dr.GRPO (bias-corrected GRPO) implemented from scratch and trained on GSM8K with `Qwen/Qwen2.5-1.5B-Instruct` and LoRA (`r=32`, `alpha=64`).

## what changed from GRPO

two things:
1. removed std normalization from the advantage (`grouped - grouped.mean(dim=1, keepdim=True)`), so easy/hard groups don't get artificially rescaled.
2. replaced per-sequence length normalization (`1/|o_i|`) with a constant divisor (`total * max_response_len`), so short completions don't get a bigger per-token gradient than long ones.

everything else (model, LoRA, `G=8`, `batch_size=6`, `lr=1e-5`, `beta=0.0`, 400 steps, seed 0) is identical to `grpo-gsm8k`.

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
| checkpoint_step_300 (best) | 0.7320 | 0.0198 | +0.2620 | significant |
| checkpoint_final (step 400) | 0.7060 | 0.0204 | +0.2360 | significant |

training reward went from 0.4729 (first 50 steps) to 0.8192 (last 50 steps), and pass@8 went from 0.8124 to 0.9694. wall clock was 4h 50m with 0 OOM skips.

## notes

the main thing i wanted to test here was whether removing `1/|o_i|` stops length compression. it helped, dropping compression from 38.7% (GRPO) to 30.3% (218.2 tokens down to 152.2), but it definitely didn't stay flat. so per-sequence length norm is only about a third of the story, and the rest is just RLVR preferring shorter correct answers.

also Dr.GRPO's mean grad norm was 0.0953 (about 2.6x smaller than GRPO's 0.2461), yet it hit the exact same final training reward (0.8192) and higher eval accuracy, which means it got there with a lot less parameter drift. the catch is it wasted 22 out of 400 steps with fully-dead batches (`dead_groups = 1.0`), 19 of those in the back half.
