import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pysat.examples.primer import Primer
from pysat.formula import CNF

from nn.activations import step

logger = logging.getLogger(__name__)


def write_dnf_file(comb, fold, outvar_name):
    """
    Write a DNF file readable by python-sat's Primer example.

    :param comb: combinations of variables
    :param fold: folder to save the file in
    :param outvar_name: name of the output variable
    :type comb: ndarray
    :type fold: str
    :type outvar_name: str
    """
    folder = Path(fold)
    folder.mkdir(parents=True, exist_ok=True)

    nb_cla = comb.shape[1]
    nb_var = comb.shape[0] if nb_cla else 0

    lines = [f"p cnf {nb_var} {nb_cla}"]
    for cla in range(nb_cla):
        clause = " ".join(str(int(np.power(-1, comb[b, cla] + 1) * (b + 1))) for b in range(nb_var))
        lines.append(f"{clause} 0")

    (folder / f"{outvar_name}.dnf").write_text("\n".join(lines) + "\n", encoding="ascii")


def export_to_dnf(
    step_name_full,
    outvar_names,
    invar_names,
    fold_bench,
    i_all_mini,
    i_all,
    o_all,
    nn,
    primer_options=None,
    verbose=False,
):
    """
    Export rules to dnf format readable by python-sat's Primer using a blackbox approach.

    :param step_names_full: names of NN-LFIT steps to process sorted by order of processing
    :param outvar_names: names of the output variables
    :param invar_names: names of the intput variables
    :param fold_bench: folder of the benchmark
    :param i_all_mini: all inputs reduced to the NN size
    :param i_all: all inputs
    :param o_all: all outputs
    :param nn: current NN
    :param primer_options: optional dict of options passed to python-sat Primer

    :type step_names_full: list of str (step_name must be chosen in {'initialized_*_*_...','constructed_*_*_...','pruned_*_*_...','discretized_*_*_...'})
    :type outvar_names: list of str
    :type invar_names: list of str
    :type fold_bench: str
    :type {i_all_mini, i_all, o_all}: ndarray
    :type nn: NeuralNet
    :shape {i_all_mini, i_all, o_all}: (transitions number, variables number)
    """
    if verbose:
        logger.info("Exporting rules to dnf files...")

    fold_bench_path = Path(fold_bench)
    fold_step = fold_bench_path / step_name_full
    fold_step.mkdir(parents=True, exist_ok=True)

    # BENCHMARK INFO FILE
    info_path = fold_bench_path / "info.txt"
    info_path.write_text("var " + " ".join(invar_names) + "\n", encoding="ascii")

    step_name = step_name_full.split("_")[0]

    if step_name == "discretized":
        out = step(nn.discretized_forward(i_all_mini)[-1])
    elif step_name == "constructed" or step_name == "pruned" or step_name == "initialized":
        out = step(nn.forward(i_all_mini)[0][-1])
    else:
        return 0

    for n in range(nn.arch[-1]):  # for each neuron of the layer
        outvar_name = outvar_names[n]
        if verbose:
            logger.info("Out var %s", outvar_name)

        est_ind = out[n, :] == 1
        est_comb = i_all.T[est_ind].T
        write_dnf_file(est_comb, str(fold_step / "est"), outvar_name)

        ref_ind = o_all[n, :] == 1
        ref_comb = i_all.T[ref_ind].T
        write_dnf_file(ref_comb, str(fold_bench_path / "ref"), outvar_name)

        ref_est_ind = ref_ind * est_ind
        ref_est_comb = i_all.T[ref_est_ind].T
        write_dnf_file(ref_est_comb, str(fold_step / "ref_est"), outvar_name)

        nest_ind = np.logical_not(est_ind)
        nref_ind = np.logical_not(ref_ind)

        est_nref_ind = est_ind * nref_ind
        est_nref_comb = i_all.T[est_nref_ind].T
        write_dnf_file(est_nref_comb, str(fold_step / "est_nref"), outvar_name)

        ref_nest_ind = ref_ind * nest_ind
        ref_nest_comb = i_all.T[ref_nest_ind].T
        write_dnf_file(ref_nest_comb, str(fold_step / "ref_nest"), outvar_name)

    return 1


def generate_rules_bb(
    fold_bench,
    step_names,
    outvar_names,
    colors,
    verbose=1,
    save_graph=False,
    primer_options=None,
):

    case_names = ["est", "ref_est", "est_nref", "ref_nest"]

    n_step = len(step_names)
    n_case = len(case_names)

    bench_path = Path(fold_bench)
    bench_name = bench_path.name

    if verbose > 0:
        logger.info("BENCHMARK: %s", bench_name)

    with open(bench_path / "info.txt") as f:
        invar_line = f.readline().strip()
        invar_names = invar_line.split(" ")[1:]

    n_cla_bench = []

    for s in range(n_step):
        step_name = step_names[s]
        if verbose > 0:
            logger.info("STEP: %s", step_name)

        fold_step = bench_path / step_name

        n_cla_step = []

        for c in range(n_case):
            case_name = case_names[c]
            if verbose > 0:
                logger.info("CASE: %s", case_name)

            fold_case = fold_step / case_name

            n_cla_case = []

            for outvar_name in outvar_names:

                # tic1 = time()
                dnf = fold_case / f"{outvar_name}.dnf"
                with open(dnf, "r") as f:
                    settings_line = f.readline().strip()
                    _, _, n_var, n_cla = settings_line.split(" ")
                    n_var_in = int(n_var)
                    n_cla_in = int(n_cla)

                rule = outvar_name + " = "

                n_cla_out = 0

                if n_var_in == 0:
                    rule += "False"
                elif n_cla_in == 2**n_var_in:
                    rule += "True"
                else:
                    cnf = CNF(from_file=dnf)
                    primer_kwargs = primer_options or {}
                    with Primer(cnf, implicates=True, **primer_kwargs) as primer:
                        fpi = True  # first prime implicate flag
                        for ivars in primer.enumerate():
                            n_cla_out += 1

                            if fpi:
                                fpi = False
                            else:
                                rule += " or "

                            fvar = True  # first var flag
                            for ivar in ivars:
                                if fvar:
                                    rule += "("
                                    fvar = False
                                else:
                                    rule += " and "

                                if ivar < 0:
                                    rule += "not(" + invar_names[abs(ivar) - 1] + ")"
                                else:
                                    rule += invar_names[ivar - 1]

                            rule += ")"

                n_cla_case.append(n_cla_out)

                if verbose > 1:
                    logger.debug(rule)

            n_cla_step.append(n_cla_case)

        n_cla_bench.append(n_cla_step)

    return n_cla_bench



def plot_terms_distrib(distrib_bench, bench_name, var_names, step_names, clause_names, colors):

    n_step = len(step_names)

    N = distrib_bench.shape[2]
    width = 1.0 / (n_step + 1.0)

    xlab = "variables["

    plt.rc("font", family="serif")
    plt.plot(0, 0)
    for s in range(n_step):
        distrib_step = distrib_bench[s]

        ind = np.arange(N) + s * width

        p1 = plt.bar(ind, distrib_step[1], width, color=colors[0])
        p2 = plt.bar(ind, distrib_step[2], width, color=colors[1], bottom=distrib_step[1])
        bott = distrib_step[1] + distrib_step[2]
        p3 = plt.bar(ind, distrib_step[3], width, color=colors[2], bottom=bott)

        xlab += step_names[s] + ","

    plt.xticks(np.arange(N) + n_step * width / 2.0, var_names, fontsize=22)
    plt.yticks(fontsize=16)

    plt.xlabel(xlab[0:-1] + "]", fontsize=18)

    plt.ylabel("number of terms", fontsize=18)
    plt.legend((p1[0], p2[0], p3[0]), clause_names, loc="upper left", prop={"size": 18})
    plt.draw()
