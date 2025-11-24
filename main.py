import logging
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
from dataclasses import dataclass

import matplotlib.pyplot as plt

from nn_lfit.black_box import export_to_dnf, generate_rules_bb, plot_terms_distrib
from nn_lfit.experiment import (
    build_output_masks,
    build_step_setup,
    execute_combined_steps,
    execute_split_steps,
    select_net_size,
    split_dataset,
)
from tools.data_loader import load_bench
from tools.logging_utils import configure_logging
from tools.utils import parse_args

CLAUSE_NAMES = ["valid", "wrong", "missing"]
COLORS = ["g", "y", "r"]
STYLES = ["-bo", "-g^", "-rs", "-cD", "-mp", "-yv", "-k*"]
VALIDATION_SIZE = 0.2  # of train data
logger = logging.getLogger(__name__)


@dataclass
class TrainSizeResult:
    test_errors: np.ndarray
    times: np.ndarray


def prepare_result_paths(name_results: str, black_box_flag: bool):
    fold_errors = f"results/errors/{name_results}"
    fold_times = f"results/times/{name_results}"
    os.makedirs(fold_errors, exist_ok=True)
    os.makedirs(fold_times, exist_ok=True)

    fold_distrib = f"results/blackBox/distrib/{name_results}"
    fold_dnf = "results/blackBox/dnf"
    if black_box_flag:
        os.makedirs(fold_distrib, exist_ok=True)
        os.makedirs(fold_dnf, exist_ok=True)

    return {
        "errors": fold_errors,
        "times": fold_times,
        "distrib": fold_distrib,
        "dnf": fold_dnf,
    }


def log_run_overview(args, step_setup):
    legends = [step_setup.step_names_all[s] for s in step_setup.result_indices]
    logger.info("Running NN-LFIT...")
    logger.info(f"Benchmarks: {args.benchmarks}")
    logger.info(f"NN-LFIT steps on combined variables: {step_setup.step_names_comb}")
    logger.info(f"NN-LFIT steps on split variables: {step_setup.step_names_split}")
    logger.info(f"Results will be plotted on {legends} over {args.n_runs} independant runs.")
    logger.info(f"Net sizes: {args.net_sizes}")
    logger.info(f"Train sizes: {args.train_sizes}")
    logger.info(f"Black box analysis: {args.black_box == 1}")
    logger.info(f"Results folder name: {args.name}")
    logger.info(f"Degree of verbose: {args.verbose}")


def main():
    args = parse_args("bool")
    configure_logging(args.verbose)
    step_setup = build_step_setup(args.comb_steps, args.split_steps)
    primer_options = {
        "solver": args.primer_solver,
        "unsorted": args.primer_unsorted == 1,
        "trim": args.primer_trim,
        "minz": args.primer_minz == 1,
        "adapt": args.primer_adapt == 1,
        "dcalls": args.primer_dcalls == 1,
        "search": args.primer_search,
        "verbose": 0,
    }

    if args.profile:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
        run_experiments(args, step_setup, primer_options)
        profiler.disable()
        profiler.dump_stats(args.profile)
        logger.info(f"cProfile stats written to {args.profile}")
    else:
        run_experiments(args, step_setup, primer_options)


def run_experiments(args, step_setup, primer_options):
    paths = prepare_result_paths(args.name, args.black_box == 1)
    log_run_overview(args, step_setup)
    plt.ioff()

    for bench_name in args.benchmarks:
        run_benchmark(bench_name, args, step_setup, primer_options, paths)


def run_benchmark(bench_name, args, step_setup, primer_options, paths):
    if args.verbose > 0:
        logger.info(f"Benchmark: {bench_name}")

    data = load_bench(bench_name)
    inputs_all = data["inputs"]
    outputs_all = data["outputs"]
    invar_names_all = data["inlabels"]
    outvar_names_all = data["outlabels"]
    n_outvar_all = outputs_all.shape[1]
    bool_flag = data["type"] == "bool"

    if args.net_sizes[0] < 0:
        net_sizes = list(range(5, n_outvar_all + 1))
    else:
        net_sizes = list(args.net_sizes)

    times_list = [[] for _ in args.train_sizes]

    for net_size in net_sizes:
        if args.verbose > 0:
            logger.info(f"Net size: {net_size}")

        inputs, outputs, _ = select_net_size(inputs_all, outputs_all, net_size)
        removed = outputs_all.shape[1] - outputs.shape[1]
        invar_names = list(invar_names_all[removed:])
        outvar_names = list(outvar_names_all[removed:])
        test_errors_list = []

        for train_idx, train_size in enumerate(args.train_sizes):
            if args.verbose > 0:
                logger.info(f"Train size: {train_size}")

            result = run_train_size(
                bench_name,
                inputs,
                outputs,
                invar_names,
                outvar_names,
                train_size,
                args,
                step_setup,
                primer_options,
                paths,
                bool_flag,
                net_size,
            )
            test_errors_list.append(result.test_errors)
            times_list[train_idx].append(result.times)

        if len(args.train_sizes) > 1:
            plot_error_curves(
                bench_name,
                test_errors_list,
                args.train_sizes,
                net_size,
                outvar_names,
                step_setup,
                paths["errors"],
                bool_flag,
            )

    if len(net_sizes) > 1:
        for idx, train_size in enumerate(args.train_sizes):
            plot_time_curves(
                bench_name,
                net_sizes,
                times_list[idx],
                train_size,
                step_setup,
                paths["times"],
            )


def run_train_size(
    bench_name,
    inputs,
    outputs,
    invar_names,
    outvar_names,
    train_size,
    args,
    step_setup,
    primer_options,
    paths,
    bool_flag,
    net_size,
) -> TrainSizeResult:
    test_errors = np.zeros((step_setup.n_total,))
    times = np.zeros((step_setup.n_total,))
    distrib_terms = (
        np.zeros((len(step_setup.result_indices), 4, outputs.shape[1]))
        if args.black_box == 1
        else None
    )
    output_masks = build_output_masks(outputs.shape[1])

    fold_bench = os.path.join(paths["dnf"], bench_name)
    if args.black_box == 1:
        os.makedirs(fold_bench, exist_ok=True)

    for run_idx in range(args.n_runs):
        if args.verbose > 0:
            logger.info(f"Run: {run_idx + 1}")

        i_train, i_test, o_train, o_test = split_dataset(
            inputs, outputs, train_size, seed=run_idx + 42
        )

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
                print_combined_metrics(
                    combined_result.test_errors,
                    combined_result.times,
                    step_setup.step_names_comb,
                    outputs.shape[1],
                    bool_flag,
                )
            if args.black_box == 1:
                export_combined_dnfs(
                    step_setup,
                    combined_result,
                    fold_bench,
                    invar_names,
                    outvar_names,
                    inputs,
                    outputs,
                    primer_options,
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
                print_split_metrics(
                    split_result.test_errors,
                    split_result.times,
                    step_setup.step_names_split,
                    outputs.shape[1],
                    bool_flag,
                )
            if args.black_box == 1 and combined_result:
                export_split_dnfs(
                    step_setup,
                    combined_result,
                    split_result,
                    fold_bench,
                    invar_names,
                    outvar_names,
                    outputs,
                    primer_options,
                )

        if args.black_box == 1:
            distrib_terms += np.array(
                generate_rules_bb(
                    fold_bench,
                    [step_setup.step_names_all[d] for d in step_setup.result_indices],
                    outvar_names,
                    COLORS,
                    verbose=args.verbose - 2,
                    save_graph=False,
                    primer_options=primer_options,
                )
            )

    test_errors /= args.n_runs + 0.0
    times /= args.n_runs + 0.0

    if args.black_box == 1 and distrib_terms is not None:
        distrib_terms /= args.n_runs + 0.0
        plot_mean_distribution(
            distrib_terms,
            bench_name,
            train_size,
            net_size,
            outvar_names,
            step_setup,
            paths["distrib"],
        )

    if args.verbose > 0:
        print_mean_metrics(
            test_errors,
            times,
            step_setup.step_names_all,
            outputs.shape[1],
            bool_flag,
        )

    return TrainSizeResult(test_errors=test_errors, times=times)


def export_combined_dnfs(
    step_setup,
    combined_result,
    fold_bench,
    invar_names,
    outvar_names,
    inputs,
    outputs,
    primer_options,
):
    for d, mask in enumerate(combined_result.input_masks):
        if d not in step_setup.result_indices:
            continue
        inputs_comb = np.copy(inputs[:, mask])
        export_to_dnf(
            step_setup.step_names_all[d],
            outvar_names,
            invar_names,
            fold_bench,
            inputs_comb.T,
            inputs.T,
            outputs.T,
            nn=combined_result.neural_nets[d],
            primer_options=primer_options,
        )


def export_split_dnfs(
    step_setup,
    combined_result,
    split_result,
    fold_bench,
    invar_names,
    outvar_names,
    outputs,
    primer_options,
):
    offset = step_setup.n_combined
    for d in range(split_result.test_errors.shape[0]):
        global_step = offset + d
        if global_step not in step_setup.result_indices:
            continue
        for v, masks in enumerate(split_result.input_masks):
            inputs_split = np.copy(combined_result.full_inputs[:, masks[d]])
            export_to_dnf(
                step_setup.step_names_all[global_step],
                [outvar_names[v]],
                invar_names,
                fold_bench,
                inputs_split.T,
                combined_result.full_inputs.T,
                outputs[:, v : v + 1].T,
                nn=split_result.neural_nets[v][d],
                primer_options=primer_options,
            )


def plot_mean_distribution(
    distrib_terms,
    bench_name,
    train_size,
    net_size,
    outvar_names,
    step_setup,
    fold_distrib,
):
    plt.figure()
    plot_terms_distrib(
        distrib_terms,
        bench_name,
        outvar_names,
        np.array(step_setup.step_names_all)[step_setup.result_indices],
        CLAUSE_NAMES,
        COLORS,
    )
    plt.savefig(
        os.path.join(fold_distrib, f"{bench_name}_{train_size}_{net_size}.png"),
        bbox_inches="tight",
    )
    plt.close()


def plot_error_curves(
    bench_name,
    test_errors_list,
    train_sizes,
    net_size,
    outvar_names,
    step_setup,
    fold_errors,
    bool_flag,
):
    legends = [step_setup.step_names_all[s] for s in step_setup.result_indices]
    plt.rc("font", family="serif")
    for s in step_setup.result_indices:
        if bool_flag:
            plt.plot(
                np.array(train_sizes) * 100,
                (np.array(test_errors_list) / (len(outvar_names) + 0.0) * 100)[:, s],
                STYLES[s],
                ms=8,
            )
        else:
            plt.plot(
                np.array(train_sizes) * 100,
                (np.array(test_errors_list))[:, s],
                STYLES[s],
                ms=8,
            )
    plt.xlabel("size of the training set (%)", fontsize=18)
    if bool_flag:
        plt.ylabel("test error, $E_{test}$ (%)", fontsize=18)
    else:
        plt.ylabel("test MSE, $E_{test}$ (%)", fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.legend(legends, prop={"size": 18})
    plt.savefig(
        os.path.join(fold_errors, f"{bench_name}_errors_{net_size}.png"),
        bbox_inches="tight",
    )
    plt.close()


def plot_time_curves(bench_name, net_sizes, times_list, train_size, step_setup, fold_times):
    legends = [step_setup.step_names_all[s] for s in step_setup.result_indices]
    plt.rc("font", family="serif")
    for s in step_setup.result_indices:
        plt.plot(
            np.array(net_sizes),
            (np.array(times_list))[:, s],
            STYLES[s],
            ms=8,
        )
    plt.plot(
        np.array(net_sizes),
        np.sum(np.array(times_list), axis=1),
        STYLES[len(legends) % len(STYLES)],
        ms=8,
    )

    plt.xlabel("size of the net", fontsize=18)
    plt.ylabel("running time (s)", fontsize=18)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.legend(legends + ["all"], loc="upper left", prop={"size": 18})
    plt.savefig(
        os.path.join(fold_times, f"{bench_name}_times_{train_size}.png"),
        bbox_inches="tight",
    )
    plt.close()


def print_combined_metrics(errors, times, step_names, n_outvar, bool_flag):
    if bool_flag:
        logger.info(
            "Test error with combined variables: %s->%s(%%) in %s seconds",
            step_names,
            errors / (n_outvar + 0.0) * 100,
            times,
        )
    else:
        logger.info(
            "Test MSE with combined variables: %s->%s in %s seconds",
            step_names,
            errors,
            times,
        )


def print_split_metrics(errors, times, step_names, n_outvar, bool_flag):
    if bool_flag:
        logger.info(
            "Test errors with split variables: %s->%s(%%) in %s seconds",
            step_names,
            errors / (n_outvar + 0.0) * 100,
            times,
        )
    else:
        logger.info(
            "Test MSE with split variables: %s->%s in %s seconds",
            step_names,
            errors,
            times,
        )


def print_mean_metrics(errors, times, step_names, n_outvar, bool_flag):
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
