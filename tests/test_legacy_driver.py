"""Exercise the legacy argument paths without enumerating states."""

import runpy
import sys

import pytest

from args_parsers import get_parser_mixed, get_parser_pure
from get_utils import get_mixed_task_name, get_optimizer
from netketx.vqs import MCMixedState


@pytest.mark.parametrize(
    ("parser", "tail"),
    [(get_parser_pure, ["RBM"]), (get_parser_mixed, ["--energy_mode", "NDM"])],
)
def test_plain_sgd_cannot_override_sr(parser, tail):
    p = parser()
    assert get_optimizer(p.parse_args(tail))[2].startswith("Adam")
    _, preconditioner, name, _ = get_optimizer(p.parse_args(["--sgd", *tail]))
    assert preconditioner is None
    assert name.startswith("SGD")
    with pytest.raises(ValueError, match=r"--use_sr.*--sgd"):
        get_optimizer(p.parse_args(["--use_sr", "--sgd", *tail]))


@pytest.mark.parametrize("mode", ["energy", "entropy"])
def test_mixed_task_without_multiplier(mode):
    args = get_parser_mixed().parse_args([f"--{mode}_mode", "NDM"])
    args, current, previous = get_mixed_task_name(args)
    assert current == previous == mode.upper()
    assert args.multiplier == 0.0
    assert args.E is None


def test_legacy_total_energy_units():
    args = get_parser_mixed().parse_args(
        ["--lamda_mode", "--ten_energy_density", "0", "--energy_density", "3", "NDM"]
    )
    args.N = 4
    args, _, _ = get_mixed_task_name(args)
    assert (args.E, args.E_density) == (-3.0, -0.75)


def test_finite_energy_probes_and_training(monkeypatch, tmp_path):
    calls = []
    estimate = MCMixedState.finite_energy_and_grad

    def record(state, operator, E, lamda):
        calls.append((E, lamda))
        return estimate(state, operator, E, lamda)

    monkeypatch.setattr(MCMixedState, "finite_energy_and_grad", record)
    monkeypatch.chdir(tmp_path)
    argv = (
        "main_mixed.py --no-cpu --log_mode --problem Ising1D --n 4 --nchains 4 "
        "--nsamples 16 --nsamples_diag 16 --niters 1 --lamda_mode "
        "--ten_energy_density 6 --lamda 0.7 NDM"
    )
    monkeypatch.setattr(sys, "argv", argv.split())
    runpy.run_module("main_mixed")
    assert calls == [(-2.4, 0.7)] * 3  # Warm-up, timed probe, VMC update.
