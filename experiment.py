"""Train or fine-tune a small character GPT on a UTF-8 text file."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from data.vocab import Solution as Vocabulary
from model.gpt import GPT
from train import Solution as Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path, help="new checkpoint path")
    parser.add_argument("--from-checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path to preserve existing checkpoints")
    if args.steps < 1 or args.lr <= 0:
        parser.error("steps and learning rate must be positive")

    text = args.corpus.read_text(encoding="utf-8")
    cut = int(len(text) * 0.8)
    train_text, valid_text = text[:cut], text[cut:]
    vocab = Vocabulary()
    if args.from_checkpoint:
        saved = torch.load(args.from_checkpoint, map_location="cpu", weights_only=True)
        stoi = saved["stoi"]
        config = saved["config"]
    else:
        stoi, _ = vocab.build_vocab(train_text)
        config = dict(vocab_size=len(stoi), context_length=8, model_dim=32,
                      num_blocks=1, num_heads=4)
    width = config["context_length"]
    if min(len(train_text), len(valid_text)) <= width:
        parser.error("both chronological splits need more tokens than the context length")
    if set(text).difference(stoi):
        parser.error("all characters must occur in the training vocabulary")

    model = GPT(**config)
    if args.from_checkpoint:
        model.load_state_dict(saved["weights"])
    train_ids = torch.tensor(vocab.encode(train_text, stoi))
    valid_ids = torch.tensor(vocab.encode(valid_text, stoi))
    # Evaluate the same held-out next-token windows before and after training.
    windows = valid_ids.unfold(0, width + 1, width)[:128]

    def validation_loss():
        model.eval()
        with torch.no_grad():
            scores = model.logits(windows[:, :-1])
            return F.cross_entropy(scores.flatten(0, 1), windows[:, 1:].reshape(-1)).item()

    before = validation_loss()
    Trainer().train(model, train_ids, args.steps, width, 8, args.lr)
    after = validation_loss()
    print(f"Held-out cross-entropy ({len(windows)} windows): {before:.4f} -> {after:.4f}")
    torch.save(dict(config=config, stoi=stoi, weights=model.state_dict()), args.output)


if __name__ == "__main__":
    main()
