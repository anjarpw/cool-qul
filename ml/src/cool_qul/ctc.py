"""CTC loss and decoding.

ctc_loss() is written out so you can read what CTC does. Training uses PyTorch's
built-in version by default (same numbers, much faster); tests check they agree.
"""

import torch
import torch.nn.functional as F

from .labels import BLANK


def ctc_loss(log_probs: torch.Tensor, label: list[int], blank: int = BLANK) -> torch.Tensor:
    """Loss for ONE recording and ONE head.

    log_probs: [slices, classes]  log-softmax output, one row per 40 ms slice
    label:     e.g. [k, t, b] as indices, no blanks, no timing

    Returns -log P(label), where P(label) is the sum of the probabilities of every
    path through the slices that collapses to the label (merge repeats, drop blanks).
    """
    T = log_probs.shape[0]

    # A blank before, between and after every label:  k t b -> _ k _ t _ b _
    ext = [blank]
    for c in label:
        ext += [c, blank]
    S = len(ext)

    # Each label needs a slice; two identical labels in a row need a blank between them.
    needed = len(label) + sum(1 for a, b in zip(label, label[1:]) if a == b)
    if T < needed:
        return torch.tensor(float("inf"))

    # "Impossible so far": a huge negative number, not -inf, whose gradient would be NaN.
    impossible = torch.tensor(-1e30)

    # alpha[s] = log of the total probability of all paths that are at ext[s] now.
    alpha = [impossible] * S
    alpha[0] = log_probs[0, ext[0]]
    if S > 1:
        alpha[1] = log_probs[0, ext[1]]

    for t in range(1, T):
        new = []
        for s in range(S):
            ways = [alpha[s]]                                    # stay
            if s >= 1:
                ways.append(alpha[s - 1])                        # move one step
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                ways.append(alpha[s - 2])                        # skip the blank between
            new.append(torch.logsumexp(torch.stack(ways), 0) + log_probs[t, ext[s]])
        alpha = new

    ends = [alpha[S - 1]] + ([alpha[S - 2]] if S > 1 else [])   # end on last label or blank
    return -torch.logsumexp(torch.stack(ends), 0)


def batch_loss(outputs: dict[str, torch.Tensor], slices: torch.Tensor, labels: list[dict],
               builtin: bool = True) -> torch.Tensor:
    """CTC per recording for every head, added together, then averaged over the batch.

    outputs: {head: [B, slices, classes]}, slices: real slice count per recording."""
    if builtin:
        total = 0
        for head, lp in outputs.items():
            targets = [torch.tensor(lab[head], dtype=torch.long) for lab in labels]
            total = total + F.ctc_loss(
                lp.permute(1, 0, 2),                             # [slices, B, classes]
                torch.cat(targets),
                input_lengths=slices,
                target_lengths=torch.tensor([len(t) for t in targets]),
                blank=BLANK, reduction="sum", zero_infinity=True)
        return total / len(labels)

    losses = []
    for i, lab in enumerate(labels):
        T = int(slices[i])
        losses.append(sum(ctc_loss(outputs[h][i, :T], lab[h]) for h in outputs))
    return torch.stack(losses).mean()


def greedy_decode(log_probs: torch.Tensor, alphabet: list[str]) -> list[str]:
    """[slices, classes] -> sounds: best label per slice, merge repeats, drop blanks."""
    out, prev = [], None
    for c in log_probs.argmax(-1).tolist():
        if c != prev and c != BLANK:
            out.append(alphabet[c])
        prev = c
    return out


def edit_distance(a: list, b: list) -> int:
    """Wrong + missing + extra items to turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]
