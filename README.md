# brick-by-brick

implementing RL post-training algorithms from scratch on Qwen2.5-1.5B-Instruct, one piece at a time.

## folder layout

each algorithm has its own folder. the plain ones (`ppo/`, `grpo/`) were my initial tries getting the basic math and loops working, and the `-gsm8k` ones (`ppo-gsm8k/`, `grpo-gsm8k/`, `drgrpo-gsm8k/`, `rloo-gsm8k/`, `dapo-gsm8k/`) are the actual full implementations trained and evaluated on GSM8K.

## results on GSM8K

all four GRPO-family runs used the same base model (`Qwen/Qwen2.5-1.5B-Instruct`), LoRA (`r=32`, `alpha=64`), `G=8`, `batch_size=6`, `lr=1e-5`, `beta=0.0`, `max_response_len=256`, seed 0, and were evaluated on the same 500-example GSM8K test slice.

| algorithm | steps | base eval@500 | final eval@500 | best checkpoint | wasted steps (dead=1.0) | length compression |
|---|---|---|---|---|---|---|
| GRPO (`grpo-gsm8k`) | 400 | 0.470 | 0.696 | 0.708 (step 100) | 10 / 400 | 38.7% |
| Dr.GRPO (`drgrpo-gsm8k`) | 400 | 0.470 | 0.706 (0.720 re-eval) | 0.732 (step 300) | 22 / 400 | 30.3% |
| RLOO (`rloo-gsm8k`) | 400 | 0.470 | 0.728 | 0.748 (step 200) | 18 / 400 | 22.2% |
| DAPO (`dapo-gsm8k`) | 250 | 0.470 | 0.700 | 0.716 (step 200) | 0 / 250 | ~32% (217 to 148) |

a few honest takeaways from comparing all four:

so first, all four land within single-seed noise of each other on eval@500 (error bars are roughly +/- 0.02 each), coz at 256 tokens Qwen2.5-1.5B-Instruct hits the dataset ceiling pretty fast. RLOO quietly came out on top across every checkpoint (0.728 final, 0.748 best at step 200), though you would need 3 seeds to call that conclusively.

second, the length compression prediction for Dr.GRPO was only partially right. GRPO compressed completions by 38.7%, Dr.GRPO dropped that to 30.3%, and RLOO (which still uses per-sequence length norm) only compressed 22.2%. so the `1/|o_i|` normalization only explains about a third of the compression, and the rest is just RLVR naturally pushing toward shorter correct answers.

third, the coolest finding came from counting fully-dead steps (where every group in the batch had zero advantage and `grad_norm = 0.000`). the two strongest baselines wasted the most steps: GRPO wasted 10, RLOO wasted 18, and Dr.GRPO wasted 22, coz the better the policy gets the more groups come back all-correct and die. DAPO's dynamic sampling dropped that to 0 out of 250.

for PPO (`ppo-gsm8k`), it was trained separately on Modal with a value head, GAE, and `max_response_len=384`. at 256 tokens (n=500) it beat base by +7.2 to +11.6 points, which looked great, until we tested at the actual 384-token training budget on the full 1319 test set and got a genuine null result (+3.5 pts plain, -1.5 pts instructed, both within noise). turns out PPO mostly learned token efficiency under a tight cap rather than better math reasoning. (also i kept the raw `samples-*.txt` and `eval_*.jsonl` dumps in `ppo-gsm8k/` so people can look through the generations, disclaimer in that folder's readme since theyre messy and include broken early runs.)
