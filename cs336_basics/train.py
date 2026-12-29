"""Train the Transformer language model.

uv run python -m cs336_basics.train --data data/sanity --out runs/sanity
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.checkpoint import load_checkpoint, save_checkpoint
from cs336_basics.data import get_batch
from cs336_basics.nn import TransformerLM, cross_entropy
from cs336_basics.optimizer import AdamW, clip_gradients, lr_cosine_schedule


def parse_args() -> argparse.Namespace:
    """All settings. The defaults are the full TinyStories run. (Nothing to fill in.)"""
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="folder with train.bin and valid.bin")
    p.add_argument("--out", type=Path, required=True, help="folder for checkpoints")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true", help="continue from <out>/ckpt.pt")
    p.add_argument("--overfit", action="store_true", help="reuse one batch (sanity test)")
    # model
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    # training: 10000 steps * 128 * 256 = 327,680,000 tokens
    p.add_argument("--max-iters", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup-iters", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # logging
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--save-every", type=int, default=500)
    return p.parse_args()


@torch.no_grad()  # no gradients needed here
def evaluate(model, data, args) -> float:
    """Average loss over a few random validation batches."""
    total = 0.0
    for _ in range(args.eval_batches):
        x, y = get_batch(data, args.batch_size, args.context_length, args.device)
        total += cross_entropy(model(x), y).item()
    return total / args.eval_batches


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # generate.py will read the model sizes from this file
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    ckpt = args.out / "ckpt.pt"

    train_data = np.memmap(args.data / "train.bin", dtype=np.uint16, mode="r")
    valid_data = np.memmap(args.data / "valid.bin", dtype=np.uint16, mode="r")

    model = TransformerLM(
        args.vocab_size,
        args.context_length,
        args.d_model,
        args.num_layers,
        args.num_heads,
        args.d_ff,
        args.rope_theta,
    ).to(args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    start = 0
    if args.resume:
        start = load_checkpoint(ckpt, model, optimizer)

    batch = get_batch(train_data, args.batch_size, args.context_length, args.device)
    t0 = time.time()
    for it in range(start, args.max_iters):
        if not args.overfit:
            batch = get_batch(train_data, args.batch_size, args.context_length, args.device)
        x, y = batch

        lr = lr_cosine_schedule(it, args.lr, args.min_lr, args.warmup_iters, args.max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad()
        loss = cross_entropy(model(x), y)
        loss.backward()
        clip_gradients(model.parameters(), args.grad_clip)
        optimizer.step()

        done = it + 1  # number of finished steps
        if done % args.log_every == 0:
            print(f"step {done}  lr {lr:.2e}  train {loss.item():.4f}  time {time.time() - t0:.0f}s")
        if done % args.eval_every == 0:
            print(f"step {done}  valid {evaluate(model, valid_data, args):.4f}")
        if done % args.save_every == 0 or done == args.max_iters:
            save_checkpoint(model, optimizer, done, ckpt)


if __name__ == "__main__":
    main()
