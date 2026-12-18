"""Training.

    python -m cool_qul.train data/synthetic --epochs 5
    python -m cool_qul.train data/recordings --epochs 80 --out outputs/run1

Each epoch: batching_with_shuffling() calls train_step() once per batch of 32:
    forward -> loss (CTC per recording, averaged) -> backward -> clip -> Adam
Then the validation error rate; the best weights are kept.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from .ctc import batch_loss, edit_distance, greedy_decode
from .data import batching_with_shuffling, collate, load_dataset
from .labels import HEADS, text_to_sounds
from .model import SoundModel


def make_train_step(model: nn.Module, optimizer: torch.optim.Optimizer, clip: float = 5.0):
    """The handler called for every batch."""
    def train_step(batch):
        model.train()
        x, slices, labels = collate(batch, train=True)
        outputs = model(x)                                   # forward, all recordings at once
        loss = batch_loss(outputs, slices, labels)           # one number for the batch
        optimizer.zero_grad()
        loss.backward()                                      # one gradient per weight
        nn.utils.clip_grad_norm_(model.parameters(), clip)   # clip
        optimizer.step()                                     # Adam
        return loss.item()
    return train_step


@torch.no_grad()
def error_rate(model: nn.Module, recordings, head: str = "joint") -> float:
    """(wrong + missing + extra sounds) / correct sounds, over the given recordings."""
    if not recordings:
        return float("nan")
    model.eval()
    errors = total = 0
    for r in recordings:
        x, slices, _ = collate([r], train=False)
        lp = model(x)[head][0, :int(slices[0])]
        heard = greedy_decode(lp, HEADS[head])
        expected = [s for s in text_to_sounds(r.text) if s in HEADS[head]]
        errors += edit_distance(heard, expected)
        total += len(expected)
    return errors / max(total, 1)


def train_recordings(train_set, val_set, epochs: int = 80, batch_size: int = 32, lr: float = 1e-3,
                     save=None, on_epoch=None, should_stop=None) -> float:
    """The training loop. Returns the best validation error (nan without a validation set).

    save(model)        called whenever the validation error improves (every epoch without one)
    on_epoch(info)     called after every epoch: {"epoch", "loss", "val_error", "best", "improved"}
    should_stop()      checked before every batch; True ends training after that batch
    """
    model = SoundModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=5)
    step = make_train_step(model, optimizer)
    stopping = should_stop or (lambda: False)

    def handler(batch):
        return None if stopping() else step(batch)

    best = float("inf")
    for epoch in range(1, epochs + 1):
        losses = [x for x in batching_with_shuffling(train_set, batch_size, handler) if x is not None]
        if not losses:
            break
        err = error_rate(model, val_set)
        loss = sum(losses) / len(losses)
        if val_set:
            scheduler.step(err)
        improved = not val_set or err < best
        if improved:
            best = err
            if save:
                save(model)
        if on_epoch:
            on_epoch({"epoch": epoch, "loss": loss, "val_error": err, "best": best, "improved": improved})
        if stopping():
            break
    return best


def train(data_dir: str, epochs: int = 80, batch_size: int = 32, lr: float = 1e-3,
          out_dir: str = "outputs") -> Path:
    recordings = load_dataset(data_dir)
    train_set = [r for r in recordings if r.split == "train"]
    val_set = [r for r in recordings if r.split == "val"]
    print(f"{len(train_set)} training and {len(val_set)} validation recordings")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_recordings(
        train_set, val_set, epochs, batch_size, lr,
        save=lambda m: torch.save(m.state_dict(), out / "best.pt"),
        on_epoch=lambda e: print(f"epoch {e['epoch']:3d}  loss {e['loss']:8.3f}  val error {e['val_error']:.3f}"))
    return out / "best.pt"


def main():
    p = argparse.ArgumentParser(description="Train the Arabic sound detector")
    p.add_argument("data", help="folder with .wav files and metadata.jsonl")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    path = train(a.data, a.epochs, a.batch_size, a.lr, a.out)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
