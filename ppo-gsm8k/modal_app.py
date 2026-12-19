# modal_app.py
import modal

app = modal.App("ppo-llm")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "peft", "bitsandbytes", "datasets", "accelerate")
    .add_local_dir(".", "/root/ppo_code")   # copies your local folder in at deploy time
)

volume = modal.Volume.from_name("ppo-data", create_if_missing=True)

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": volume},
    timeout=60 * 60 * 6,   # 6h ceiling, generous padding over the ~1.5-2h estimate
)
def run_smoke():
    import sys
    sys.path.insert(0, "/root/ppo_code")   # see mount note below
    from config import PPOConfig
    from train import train

    cfg = PPOConfig()
    cfg.max_steps = 5
    cfg.save_every = 9999   # push checkpointing out of range, pure timing run
    train(cfg)
    volume.commit()   # flush trainlog.jsonl / anything written to /data before the container exits


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": volume},
    timeout=60 * 60 * 6,
)
def run_full():
    import sys
    sys.path.insert(0, "/root/ppo_code")
    from config import PPOConfig
    from train import train

    train(PPOConfig())
    volume.commit()



@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/data": volume},
    timeout=60 * 60 * 2,
)
def run_eval(limit: int = 500, response_lens: str = "256,384"):
    import sys
    sys.path.insert(0, "/root/ppo_code")
    from eval import main

    lens = tuple(int(x) for x in response_lens.split(","))
    main(limit=limit, response_lens=lens)