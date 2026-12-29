"""Train a BPE tokenizer and turn text files into uint16 token IDs.

uv run python -m cs336_basics.prepare_data --train data/train.txt --valid data/valid.txt \
    --vocab-size 10000 --out data/tinystories
"""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm

EOT = "<|endoftext|>"


def documents(path: Path) -> Iterator[str]:
    """Yield one story at a time, without loading the whole file. (Nothing to fill in.)"""
    rest = ""
    with open(path, encoding="utf-8") as f:
        while block := f.read(1 << 20):
            *docs, rest = (rest + block).split(EOT)
            yield from (d for d in docs if d.strip())
    if rest.strip():
        yield rest


def train_tokenizer(path: Path, vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    # byte-level, the same idea as GPT-2
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes
    )
    tokenizer.train_from_iterator(documents(path), trainer=trainer)
    return tokenizer


def encode_file(tokenizer: Tokenizer, path: Path, out: Path) -> None:
    """Write every token ID of the file to `out`, two bytes each."""
    eot_id = tokenizer.token_to_id(EOT)
    with open(out, "wb") as f:
        for doc in tqdm(documents(path), desc=out.name):
            ids = tokenizer.encode(doc).ids
            ids.append(eot_id)  # mark where this story ends
            np.array(ids, dtype=np.uint16).tofile(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    # 1. train on the training text only, then save it
    tokenizer = train_tokenizer(args.train, args.vocab_size)
    tokenizer.save(str(args.out / "tokenizer.json"))
    # 2. encode both files with the same tokenizer
    encode_file(tokenizer, args.train, args.out / "train.bin")
    encode_file(tokenizer, args.valid, args.out / "valid.bin")


if __name__ == "__main__":
    main()
