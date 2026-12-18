import math

import torch
import torch.nn.functional as F

from cool_qul.ctc import batch_loss, ctc_loss, edit_distance, greedy_decode


def test_four_slice_example():
    # blank, b, t over 4 slices (40 ms each); label "b t"; 15 valid paths sum to 0.524
    p = torch.tensor([[.2, .7, .1], [.6, .3, .1], [.2, .1, .7], [.7, .1, .2]]).log()
    assert abs(ctc_loss(p, [1, 2]).item() + math.log(0.524)) < 1e-4


def test_matches_pytorch():
    torch.manual_seed(0)
    for T, label in [(30, [3, 5, 3]), (20, [4, 4, 2, 9]), (8, [1, 1, 1])]:
        lp = torch.randn(T, 12).log_softmax(-1)
        ref = F.ctc_loss(lp.unsqueeze(1), torch.tensor([label]), torch.tensor([T]),
                         torch.tensor([len(label)]), reduction="sum")
        assert abs(ctc_loss(lp, label).item() - ref.item()) < 1e-3


def test_too_few_slices():
    lp = torch.randn(2, 5).log_softmax(-1)
    assert math.isinf(ctc_loss(lp, [1, 1]).item())       # needs 3 slices: 1 _ 1


def test_batch_loss_builtin_equals_manual():
    torch.manual_seed(1)
    outputs = {"a": torch.randn(2, 12, 6).log_softmax(-1), "b": torch.randn(2, 12, 4).log_softmax(-1)}
    slices = torch.tensor([12, 9])
    labels = [{"a": [1, 2, 3], "b": [1]}, {"a": [5], "b": [2, 3]}]
    fast = batch_loss(outputs, slices, labels, builtin=True)
    slow = batch_loss(outputs, slices, labels, builtin=False)
    assert abs(fast.item() - slow.item()) < 1e-3


def test_gradient_has_no_nan():
    lp = torch.randn(10, 5, requires_grad=True)
    ctc_loss(lp.log_softmax(-1), [1, 2, 1]).backward()
    assert not torch.isnan(lp.grad).any()


def test_greedy_decode_and_edit_distance():
    alphabet = ["_", "k", "a"]
    best = torch.tensor([1, 1, 0, 2, 2, 0, 2])            # k k _ a a _ a
    lp = F.one_hot(best, 3).float().log()
    assert greedy_decode(lp, alphabet) == ["k", "a", "a"]
    assert edit_distance(list("kataba"), list("katab")) == 1
