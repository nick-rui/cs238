"""Unit tests for the recurrent (GRU) optimizer-control policy."""

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/recurrent_policy"))
import experiment as exp  # noqa: E402


def test_warm_init_matches_feedforward():
    e, f, _, _ = exp.load_engines("regular")
    for suite in ("regular", "extreme"):
        for fam in exp.FAMILIES:
            c = exp.warm_config(suite, fam)
            gru = exp.make_gru_policy(fam, 338, c, e, f)
            ff = e.policy("gradient", 338, warm=c) if fam == "SGD" else f.policy(fam, "gradient", 338, warm=c)
            inp = torch.randn(4, 9 if fam == "SGD" else 10)
            gru.reset()
            with torch.no_grad():
                out_gru = gru(inp)
                out_ff = ff(inp)
            diff = (out_gru - out_ff).abs().max().item()
            assert diff == 0.0, f"{suite}/{fam}: init diff {diff}"
            gru.reset()
    print("PASS: warm_init_matches_feedforward")


def test_memory_and_reset():
    e, f, _, _ = exp.load_engines("regular")
    c = exp.warm_config("regular", "Adam")
    gru = exp.make_gru_policy("Adam", 338, c, e, f)
    # Give head non-zero weights so hidden state differences appear in outputs
    with torch.no_grad():
        torch.manual_seed(0)
        gru.head.weight.normal_(0, 0.5)
    x1 = torch.randn(2, 10)
    x2 = torch.randn(2, 10)
    x3 = torch.randn(2, 10)

    # Sequence A: x1 -> x3
    gru.reset()
    with torch.no_grad():
        _ = gru(x1)
        out_a = gru(x3).clone()

    # Sequence B: x2 -> x3 (different history, same current obs x3)
    gru.reset()
    with torch.no_grad():
        _ = gru(x2)
        out_b = gru(x3).clone()

    assert (out_a - out_b).abs().max().item() > 1e-4, "GRU output did not depend on history"

    # Sequence A repeated after reset must be bit-identical
    gru.reset()
    with torch.no_grad():
        _ = gru(x1)
        out_a2 = gru(x3).clone()
    assert torch.equal(out_a, out_a2), "GRU reset did not produce identical outputs"
    gru.reset()
    print("PASS: memory_and_reset")


def test_bptt_gradients_all_families():
    e, f, b, _ = exp.load_engines("regular")
    torch.set_num_threads(1)
    for fam in exp.FAMILIES:
        c = exp.warm_config("regular", fam)
        gru = exp.make_gru_policy(fam, 338, c, e, f)
        # Set small non-zero head weights so gradient flows into GRUCell at step 0 too
        with torch.no_grad():
            gru.head.weight.fill_(0.01)
        rr, _, logp, rewards = exp.rollout_once(
            fam, [5000000, 5000001], ["mixed", "single_train"],
            e, f, b, pol=gru, warm=c, training=True,
        )
        assert logp.shape == (2, 40) and rewards.shape == (2, 40)
        assert gru._h is None, "Hidden state not cleared after rollout"
        returns = rewards.flip(1).cumsum(1).flip(1)
        (-(logp * returns.detach()).mean()).backward()
        for name, p in gru.named_parameters():
            assert p.grad is not None, f"{fam}: missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"{fam}: non-finite grad on {name}"
            assert p.grad.abs().max().item() > 0, f"{fam}: zero grad on {name}"
    print("PASS: bptt_gradients_all_families")


if __name__ == "__main__":
    test_warm_init_matches_feedforward()
    test_memory_and_reset()
    test_bptt_gradients_all_families()
    print("ALL UNIT TESTS PASSED")
