"""Continue a prompt with a trained model.

uv run python -m cs336_basics.generate --run runs/sanity --prompt "Once upon a time"
"""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from cs336_basics.nn import TransformerLM, softmax

EOT = "<|endoftext|>"


def sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """Pick one token ID from the scores of shape (vocab_size,)."""
    if temperature == 0:
        return int(logits.argmax())
    probs = softmax(logits / temperature, dim=-1)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    before = sorted_probs.cumsum(dim=-1) - sorted_probs  # total of the MORE likely tokens
    sorted_probs[before >= top_p] = 0.0
    choice = torch.multinomial(sorted_probs, 1)
    return int(sorted_ids[choice])


@torch.no_grad()
def generate(model, ids: list[int], max_new_tokens: int, context_length: int,
             eot_id: int, temperature: float, top_p: float, device: str) -> list[int]:
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-context_length:]], device=device)
        logits = model(x)[0, -1]
        next_id = sample(logits, temperature, top_p)
        if next_id == eot_id:
            break
        ids.append(next_id)
    return ids


def main() -> None:
    """Load the run and print the text. (Nothing to fill in.)"""
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="the --out folder used in training")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--tokenizer", type=Path, help="default: tokenizer.json in the training data folder")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    config = json.loads((args.run / "config.json").read_text())
    model = TransformerLM(
        config["vocab_size"], config["context_length"], config["d_model"], config["num_layers"],
        config["num_heads"], config["d_ff"], config["rope_theta"],
    ).to(args.device)
    checkpoint = torch.load(args.run / "ckpt.pt", map_location=args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = Tokenizer.from_file(str(args.tokenizer or Path(config["data"]) / "tokenizer.json"))
    ids = generate(
        model, tokenizer.encode(args.prompt).ids, args.max_new_tokens, config["context_length"],
        tokenizer.token_to_id(EOT), args.temperature, args.top_p, args.device,
    )
    print(tokenizer.decode(ids))


if __name__ == "__main__":
    main()
