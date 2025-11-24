import sys

import pytest

from tools import utils


@pytest.fixture(autouse=True)
def reset_argv():
    original = sys.argv[:]
    yield
    sys.argv = original


def test_parse_args_bool_defaults():
    sys.argv = ["prog"]
    args = utils.parse_args("bool")

    assert args.benchmarks == ["mammalian"]
    assert args.net_sizes == [0]
    assert args.train_sizes == [0.1]
    assert args.n_runs == 1
    assert args.black_box == 0
    assert args.name == "fold"
    assert args.verbose == 1
    assert args.profile == ""
    assert args.comb_steps == ["initialized+"]
    assert args.split_steps == []


def test_parse_args_dream4_defaults():
    sys.argv = ["prog"]
    args = utils.parse_args("dream4")

    assert args.net_ids == [1]
    assert args.is_size == 100
    assert args.train_size == 1.0
    assert args.dual_knock_out == 0
    assert args.name == "fold"
    assert args.verbose == 1
    assert args.profile == ""
    assert args.comb_steps == ["initialized+"]
    assert args.split_steps == []
