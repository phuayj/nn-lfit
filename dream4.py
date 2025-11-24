import logging
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
from copy import deepcopy

import matplotlib.pyplot as plt

from nn_lfit.experiment import (
    build_output_masks,
    build_step_setup,
    execute_combined_steps,
    execute_split_steps,
    split_dataset,
)
from tools.data_loader import load_dream4
from tools.logging_utils import configure_logging
from tools.utils import parse_args

VALIDATION_SIZE = 0.2
logger = logging.getLogger(__name__)


def main():
    args = parse_args("dream4")
    configure_logging(args.verbose)
    step_setup = build_step_setup(args.comb_steps, args.split_steps)

    if args.profile:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
        run_experiments(args, step_setup)
        profiler.disable()
        profiler.dump_stats(args.profile)
        logger.info("cProfile stats written to %s", args.profile)
    else:
        run_experiments(args, step_setup)


def run_experiments(args, step_setup):
    logger.info("Running NN-LFIT...")
    logger.info("Net ids: %s", args.net_ids)
    logger.info("Net size: %s", args.is_size)
    logger.info("NN-LFIT steps on combined variables: %s", step_setup.step_names_comb)
    logger.info("NN-LFIT steps on split variables: %s", step_setup.step_names_split)
    logger.info(
        "Results will be given on %s",
        [step_setup.step_names_all[s] for s in step_setup.result_indices],
    )
    logger.info("Train size: %s", args.train_size)
    logger.info("Results folder name: %s", args.name)
    logger.info("Degree of verbose: %s", args.verbose)

    plt.ioff()
    fold_dual = os.path.join("results/dual_knock_out", args.name)
    if args.dual_knock_out == 1:
        os.makedirs(fold_dual, exist_ok=True)

    test_errors_list = []

    for net_id in args.net_ids:
        if args.verbose > 0:
            logger.info("Net id: %s", net_id)
        test_errors = run_network(
            net_id,
            args,
            step_setup,
            fold_dual,
        )
        test_errors_list.append(test_errors)


def run_network(net_id, args, step_setup, fold_dual):
    drug_flag = True
    data = load_dream4(is_size=args.is_size, net_id=net_id, drug_flag=drug_flag)
    inputs = data["inputs"]
    outputs = data["outputs"]
    bool_flag = data["type"] == "bool"

    wildtype = data["wildtype"].reshape((outputs.shape[1], 1))
    dual_knock_out_indexes = data["dualKnockOutIndexes"] - 1

    test_errors = np.zeros((step_setup.n_total,))
    times = np.zeros((step_setup.n_total,))
    output_masks = build_output_masks(outputs.shape[1])

    i_train, i_test, o_train, o_test = split_dataset(inputs, outputs, args.train_size, seed=42)

    combined_result = execute_combined_steps(
        i_train,
        i_test,
        o_train,
        o_test,
        inputs,
        step_setup,
        VALIDATION_SIZE,
        bool_flag,
        args.verbose,
    )

    if combined_result:
        test_errors[: step_setup.n_combined] += combined_result.test_errors
        times[: step_setup.n_combined] += combined_result.times
        if args.verbose > 0:
            log_metrics(
                combined_result.test_errors,
                combined_result.times,
                step_setup.step_names_comb,
                outputs.shape[1],
                bool_flag,
                args.train_size,
                prefix="combined",
            )
        if args.dual_knock_out == 1:
            export_dual_knockouts_combined(
                combined_result,
                step_setup,
                fold_dual,
                args.is_size,
                net_id,
                wildtype,
                dual_knock_out_indexes,
            )
        base_nn = combined_result.neural_nets[-1]
    else:
        base_nn = None

    split_result = execute_split_steps(
        combined_result.train_inputs if combined_result else i_train,
        combined_result.test_inputs if combined_result else i_test,
        outputs,
        o_train,
        o_test,
        step_setup,
        VALIDATION_SIZE,
        bool_flag,
        args.verbose,
        base_nn,
        output_masks=output_masks,
    )

    if split_result:
        offset = step_setup.n_combined
        test_errors[offset:] += split_result.test_errors
        times[offset:] += split_result.times
        if args.verbose > 0:
            log_metrics(
                split_result.test_errors,
                split_result.times,
                step_setup.step_names_split,
                outputs.shape[1],
                bool_flag,
                args.train_size,
                prefix="split",
            )
        if args.dual_knock_out == 1 and combined_result:
            export_dual_knockouts_split(
                split_result,
                combined_result,
                step_setup,
                fold_dual,
                args.is_size,
                net_id,
                wildtype,
                dual_knock_out_indexes,
            )

    if args.verbose > 0:
        log_mean_metrics(
            test_errors,
            times,
            step_setup.step_names_all,
            outputs.shape[1],
            bool_flag,
        )

    return test_errors


def export_dual_knockouts_combined(
    combined_result,
    step_setup,
    fold_dual,
    is_size,
    net_id,
    wildtype,
    dual_knock_out_indexes,
):
    for d in range(step_setup.n_combined):
        if d not in step_setup.result_indices:
            continue
        filepath = os.path.join(
            fold_dual,
            f"{step_setup.step_names_all[d]}_insilico_size{is_size}_{net_id}_nonoise_dualknockouts.tsv",
        )
        with open(filepath, "w") as file:
            nn_comb = deepcopy(combined_result.neural_nets[d])
            n_drug = len(
                combined_result.input_masks[d][combined_result.input_masks[d] > is_size - 1]
            )
            mask = combined_result.input_masks[d][combined_result.input_masks[d] <= is_size - 1]
            for _ in range(n_drug):
                nn_comb.remove_neurons([[nn_comb.arch[0] - 1], [], []])

            for dkoi in dual_knock_out_indexes:
                state = np.copy(wildtype)
                prev_state = np.copy(wildtype)
                state[dkoi] = 0
                state = np.copy(state[mask])

                while True:
                    state = nn_comb.forward(state)[0][-1]
                    state[dkoi] = 0
                    if (np.abs(prev_state - state) < 10e-5).all():
                        break
                    prev_state = np.copy(state)
                    state = np.copy(state[mask])

                for val in state:
                    file.write(format(val[0], ".6f") + "\t")
                file.write("\n")


def export_dual_knockouts_split(
    split_result,
    combined_result,
    step_setup,
    fold_dual,
    is_size,
    net_id,
    wildtype,
    dual_knock_out_indexes,
):
    offset = step_setup.n_combined
    n_outvar = wildtype.shape[0]
    for d in range(split_result.test_errors.shape[0]):
        global_step = offset + d
        if global_step not in step_setup.result_indices:
            continue
        filepath = os.path.join(
            fold_dual,
            f"{step_setup.step_names_all[global_step]}_insilico_size{is_size}_{net_id}_nonoise_dualknockouts.tsv",
        )
        with open(filepath, "w") as file:
            for dkoi in dual_knock_out_indexes:
                prev_state = np.copy(wildtype)
                prev_state[dkoi] = 0
                state = np.zeros((prev_state.shape))
                while True:
                    for v in range(n_outvar):
                        nn_split = deepcopy(split_result.neural_nets[v][d])
                        n_drug = len(
                            split_result.input_masks[v][d][
                                split_result.input_masks[v][d] > is_size - 1
                            ]
                        )
                        mask = split_result.input_masks[v][d][
                            split_result.input_masks[v][d] <= is_size - 1
                        ]

                        for _ in range(n_drug):
                            nn_split.remove_neurons([[nn_split.arch[0] - 1], [], []])

                        state[v] = nn_split.forward(prev_state[mask])[0][-1][0]
                    state[dkoi] = 0
                    if (np.abs(prev_state - state) < 10e-5).all():
                        break
                    prev_state = np.copy(state)
                    for val in state:
                        file.write(format(val[0], ".6f") + "\t")
                    file.write("\n")


def log_metrics(errors, times, step_names, n_outvar, bool_flag, train_size, prefix):
    if bool_flag:
        label = "Validation" if train_size == 1 else "Test"
        logger.info(
            "%s error with %s variables: %s->%s(%%) in %s seconds",
            label,
            prefix,
            step_names,
            errors / (n_outvar + 0.0) * 100,
            times,
        )
    else:
        label = "Validation" if train_size == 1 else "Test"
        logger.info(
            "%s MSE with %s variables: %s->%s in %s seconds",
            label,
            prefix,
            step_names,
            errors,
            times,
        )


def log_mean_metrics(errors, times, step_names, n_outvar, bool_flag):
    if bool_flag:
        logger.info(
            "Mean test errors on all runs: %s->%s(%%) in %s seconds",
            step_names,
            errors / (n_outvar + 0.0) * 100,
            times,
        )
    else:
        logger.info(
            "Mean test MSE on all runs: %s->%s in %s seconds",
            step_names,
            errors,
            times,
        )


if __name__ == "__main__":
    main()
