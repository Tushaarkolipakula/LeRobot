"""lerobot-train with a hard cap on this process's GPU memory (so it can never squeeze other GPU jobs)."""
import os, sys

if __name__ == "__main__":
    import torch
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRACTION", "0.5")))
    from lerobot.scripts.lerobot_train import main
    sys.exit(main())
