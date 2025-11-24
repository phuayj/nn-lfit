"""Shared helpers to run NN-LFIT experiments.

The original scripts had a lot of in-line logic for step parsing, dataset
splitting and invoking ``run_nn_lfit``.  Centralising the routines here keeps
the entrypoints small and makes it easier to test the pieces in isolation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from nn_lfit.funcs import run_nn_lfit


@dataclass
class StepSetup:
    """Container describing which NN-LFIT steps to run."""

    step_names_comb: List[str]
    step_names_split: List[str]
    step_names_all: List[str]
    result_indices: np.ndarray

    @property
    def n_combined(self) -> int:
        return len(self.step_names_comb)

    @property
    def n_split(self) -> int:
        return len(self.step_names_split)

    @property
    def n_total(self) -> int:
        return len(self.step_names_all)


@dataclass
class CombinedRunResult:
    test_errors: np.ndarray
    times: np.ndarray
    neural_nets: list
    input_masks: list
    train_inputs: np.ndarray
    test_inputs: np.ndarray
    full_inputs: np.ndarray


@dataclass
class SplitRunResult:
    test_errors: np.ndarray
    times: np.ndarray
    neural_nets: list
    input_masks: list


def build_step_setup(comb_steps: Sequence[str], split_steps: Sequence[str]) -> StepSetup:
    """Prepare step metadata used by both entrypoints."""
    result_indices: List[int] = []
    step_names_comb: List[str] = []
    step_names_split: List[str] = []

    for i, step_name in enumerate(comb_steps):
        if step_name.endswith("+"):
            step_names_comb.append(step_name[0:-1])
            result_indices.append(i)
        else:
            step_names_comb.append(step_name)

    n_step_comb = len(step_names_comb)

    for i, step_name in enumerate(split_steps):
        if step_name.endswith("+"):
            step_names_split.append(step_name[0:-1])
            result_indices.append(n_step_comb + i)
        else:
            step_names_split.append(step_name)

    step_names_all = [f"{name}_comb" for name in step_names_comb] + [
        f"{name}_split" for name in step_names_split
    ]

    return StepSetup(
        step_names_comb=step_names_comb,
        step_names_split=step_names_split,
        step_names_all=step_names_all,
        result_indices=np.array(result_indices),
    )


def split_dataset(
    inputs: np.ndarray, outputs: np.ndarray, train_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Consistent train/test split with a per-run seed."""
    if train_size >= 1.0:
        idx = np.random.RandomState(seed).permutation(inputs.shape[0])
        i_train = inputs[idx]
        o_train = outputs[idx]
        i_test = inputs[:0]
        o_test = outputs[:0]
    else:
        i_train, i_test, o_train, o_test = train_test_split(
            inputs, outputs, test_size=1.0 - train_size, random_state=seed
        )
    return i_train, i_test, o_train, o_test


def select_net_size(
    inputs_all: np.ndarray, outputs_all: np.ndarray, net_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask inputs/outputs according to the requested network size."""
    if net_size <= 0 or net_size >= outputs_all.shape[1]:
        return (
            np.copy(inputs_all),
            np.copy(outputs_all),
            np.ones((inputs_all.shape[0],), dtype=bool),
        )

    n_rm = outputs_all.shape[1] - net_size
    mask = np.sum(inputs_all[:, 0:n_rm], axis=1) == n_rm
    inputs = np.copy(inputs_all[mask, n_rm:])
    outputs = np.copy(outputs_all[mask, n_rm:])
    return inputs, outputs, mask


def build_output_masks(n_outvar: int):
    """Precompute per-variable masks to avoid repeated allocation during split runs."""
    column_masks = [np.ones(n_outvar, dtype=bool) for _ in range(n_outvar)]
    for idx in range(n_outvar):
        column_masks[idx][idx] = False
    return column_masks


def execute_combined_steps(
    i_train: np.ndarray,
    i_test: np.ndarray,
    o_train: np.ndarray,
    o_test: np.ndarray,
    full_inputs: np.ndarray,
    step_setup: StepSetup,
    validation_size: float,
    bool_flag: bool,
    verbose: int,
) -> CombinedRunResult | None:
    """Run the combined-variable part of NN-LFIT."""
    if step_setup.n_combined == 0:
        return None

    results = run_nn_lfit(
        i_train,
        i_test,
        o_train,
        o_test,
        validation_size,
        step_names_full=step_setup.step_names_all[: step_setup.n_combined],
        bool_flag=bool_flag,
        verbose=verbose - 1,
        plot=False,
    )

    i_train_comb = np.copy(i_train[:, results[2][-1]])
    i_test_comb = np.copy(i_test[:, results[2][-1]])
    inputs_comb = np.copy(full_inputs[:, results[2][-1]])

    return CombinedRunResult(
        test_errors=np.array(results[0]),
        times=np.array(results[3]),
        neural_nets=results[1],
        input_masks=results[2],
        train_inputs=i_train_comb,
        test_inputs=i_test_comb,
        full_inputs=inputs_comb,
    )


def execute_split_steps(
    i_train_comb: np.ndarray,
    i_test_comb: np.ndarray,
    outputs: np.ndarray,
    o_train: np.ndarray,
    o_test: np.ndarray,
    step_setup: StepSetup,
    validation_size: float,
    bool_flag: bool,
    verbose: int,
    base_neural_net,
    output_masks=None,
) -> SplitRunResult | None:
    """Run the split-variable part of NN-LFIT across all outputs."""
    if step_setup.n_split == 0:
        return None

    err = np.zeros((step_setup.n_split,))
    tim = np.zeros((step_setup.n_split,))
    nns_split = []
    masks_split = []
    column_masks = output_masks or build_output_masks(outputs.shape[1])

    for mask_keep in column_masks:
        outrm = np.where(~mask_keep)[0].tolist()

        # Slice instead of np.delete to avoid extra list handling.
        o_train_split = o_train[:, mask_keep]
        o_test_split = o_test[:, mask_keep]

        if base_neural_net is not None:
            nn_split = deepcopy(base_neural_net)
            nn_split.remove_neurons([[], [], outrm])
        else:
            nn_split = 0

        results = run_nn_lfit(
            i_train_comb,
            i_test_comb,
            o_train_split,
            o_test_split,
            validation_size,
            neuralNet=nn_split,
            step_names_full=step_setup.step_names_all[step_setup.n_combined :],
            bool_flag=bool_flag,
            verbose=verbose - 1,
            plot=False,
        )

        err += np.array(results[0])
        tim += np.array(results[3])
        nns_split.append(results[1])
        masks_split.append(results[2])

    return SplitRunResult(
        test_errors=err, times=tim, neural_nets=nns_split, input_masks=masks_split
    )
