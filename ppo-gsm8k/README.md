# ppo-gsm8k

PPO implemented from scratch (actor + value head + GAE + adaptive KL) and trained on GSM8K on Modal with `Qwen/Qwen2.5-1.5B-Instruct` and LoRA.

## what went into getting it stable

this took 11 runs to get clean. early on i caught two GAE bugs, detached the value head from the actor backbone, and after an external review pivoted to critic-only warmup, advantage whitening, separated grad clipping, `gamma = 1.0`, and a KL beta floor (Run 8). in Run 10/11 i raised `max_response_len` to 384 and rewrote the training prompt to ask for plain arithmetic instead of LaTeX and a single `Final answer: <number>` line, which dropped `truncated_frac` from ~0.17-0.33 down to ~0.02-0.08.

## results

this is the honest part. at a tight 256-token eval cap (n=500), the trained checkpoint beat base clearly:

```
256 tokens, n=500
                plain    instr
base            0.402    0.452
checkpoint      0.474    0.568
delta          +0.072   +0.116
               (sig)    (sig)
```

but when we evaluated at the actual 384-token budget it was trained on across the full GSM8K test set (n=1319), the gap vanished:

```
384 tokens, n=1319 (full gsm8k test)
                plain    instr
base            0.609    0.635
checkpoint      0.644    0.619
delta          +0.035   -0.015
             (noise)   (noise)
```

## takeaway

the 384-token result is a genuine null (going from n=500 to n=1319 made all three deltas shrink toward zero while error bars tightened from +/- 0.030 to +/- 0.019). the +7 to +11 point wins at 256 tokens are real, even with zero instruction on either side (plain/plain +7.2 pts), which means RL baked token efficiency into the weights (dropping LaTeX bloat and repetition). once you loosen the cap to 384 tokens so the base model can finish its longer derivations without getting cut off, both models converge.

## about the raw logs in this folder

i left the `samples-*.txt` and `eval_*.jsonl` files in here on purpose in case anyone wants to dig through what the model actually generated across runs. just a heads up that they are raw, unedited dumps from the runs (about 11mb total), so they are pretty messy, include the broken/early runs too (like `samples-1.txt` before things stabilized in `samples-9-the first stable one.txt`), and the `eval_*.jsonl` files are just the 100 and 500 example snapshots from eval time rather than the full 1319 test run.
