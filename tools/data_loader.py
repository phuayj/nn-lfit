import logging
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

logger = logging.getLogger(__name__)


def load_bench(bench_name: str):
    """
    Recover data from benchmarks.
    """

    bench_path = Path("benchmarks") / f"{bench_name}.st"
    data: Dict[str, object] = {}

    with bench_path.open(encoding="ascii") as bench_file:
        labels_line = bench_file.readline().strip()
        data["inlabels"] = labels_line.split(" ")[1:]
        data["outlabels"] = list(data["inlabels"])

        var_values, var_order = _parse_var_value_lines(bench_file)
        idx_by_var = {name: idx for idx, name in enumerate(var_order)}

        transitions = _read_transitions(bench_file)

    n_var = len(data["inlabels"])
    data["inputs"] = np.zeros((len(transitions), n_var), dtype=int)
    data["outputs"] = np.zeros((len(transitions), n_var), dtype=int)

    for t, (lhs, rhs) in enumerate(transitions):
        data["inputs"][t] = _assignments_to_row(lhs, idx_by_var, var_values, t)
        data["outputs"][t] = _assignments_to_row(rhs, idx_by_var, var_values, t)

    data["type"] = "bool"
    return data


def _parse_var_value_lines(bench_file) -> tuple[Dict[str, List[int]], List[str]]:
    """Parse VAR lines until the transition block begins."""
    var_values: Dict[str, List[int]] = {}
    var_order: List[str] = []
    while True:
        pos = bench_file.tell()
        line = bench_file.readline()
        if not line or not line.startswith("VAR"):
            bench_file.seek(pos)
            break

        tokens = line.strip().split()
        if len(tokens) < 3:
            continue
        var = tokens[1]
        values = [int(v) for v in tokens[2:]]
        var_values[var] = values
        var_order.append(var)
    return var_values, var_order


def _read_transitions(bench_file) -> List[tuple[str, str]]:
    transitions: List[tuple[str, str]] = []
    for line in bench_file:
        striped = line.strip()
        if not striped:
            continue
        if ":" not in striped:
            logger.error("Invalid transition line (missing colon): %s", striped)
            continue
        lhs, rhs = striped.split(":", 1)
        transitions.append((lhs.strip(), rhs.strip()))
    return transitions


def _assignments_to_row(
    part: str,
    idx_by_var: Dict[str, int],
    allowed_values: Dict[str, Iterable[int]],
    transition_idx: int,
) -> np.ndarray:
    """Convert 'a=0 b=1' style tokens into an ordered row."""
    row = np.zeros(len(idx_by_var), dtype=int)
    for token in part.split():
        if "=" not in token:
            logger.error("Malformed token in transition %s: %s", transition_idx, token)
            continue
        name, raw_val = token.split("=", 1)
        if name not in idx_by_var:
            logger.error("Unknown variable %s in transition %s", name, transition_idx)
            continue
        val = int(raw_val)
        if val not in allowed_values.get(name, []):
            logger.error("Error in transition %s: %s not in %s values.", transition_idx, val, name)
        row[idx_by_var[name]] = val
    return row


def load_dream4(is_size, net_id, drug_flag):
    """
    Recover data from Dream4 training data.
    """

    from re import split

    with open(
        "DREAM4/Size "
        + str(is_size)
        + "/DREAM4 training data/insilico_size"
        + str(is_size)
        + "_"
        + str(net_id)
        + "/insilico_size"
        + str(is_size)
        + "_"
        + str(net_id)
        + "_timeseries.tsv",
        "r",
    ) as bench_file:

        data = {}

        header = split('"\t"', bench_file.readline()[1:-2])
        data["inlabels"] = header[1:]
        data["outlabels"] = deepcopy(data["inlabels"])

        data["time"] = [t * 50 for t in range(21)]

        data["timeseries"] = []

        if is_size == 10:
            n_ts = 5
        else:
            n_ts = 10

        if drug_flag:
            start_tp = 0
        else:
            start_tp = 10

        data["time"] = [t * 50 for t in range(start_tp, 21)]

        for n in range(n_ts):
            if drug_flag:
                drugs = [0] * n_ts
                drugs[n] = 1
                data["inlabels"].append("D" + str(n + 1))
            data["timeseries"].append([])
            bench_file.readline()
            for t in range(21):
                if t < start_tp:
                    bench_file.readline()
                else:
                    data["timeseries"][n].append(
                        [float(x) for x in split("\t", bench_file.readline()[0:-1])[1:]]
                    )
                if drug_flag:
                    if t == 10:
                        drugs[n] = 0
                    data["timeseries"][n][t].extend(drugs)
            data["timeseries"][n] = np.asarray(data["timeseries"][n])

        N_trans = data["timeseries"][0].shape[0] - 1
        N_var = data["timeseries"][0].shape[1]
        data["inputs"] = np.zeros((N_trans * n_ts, N_var))
        data["outputs"] = np.zeros((N_trans * n_ts, N_var))

        for n in range(n_ts):
            data["inputs"][n * N_trans : (n + 1) * N_trans] = data["timeseries"][n][0:-1]
            data["outputs"][n * N_trans : (n + 1) * N_trans] = data["timeseries"][n][1:]

        data["outputs"] = data["outputs"][:, 0:is_size]

        data["type"] = "float"

    with open(
        "DREAM4/Size "
        + str(is_size)
        + "/DREAM4 training data/insilico_size"
        + str(is_size)
        + "_"
        + str(net_id)
        + "/insilico_size"
        + str(is_size)
        + "_"
        + str(net_id)
        + "_wildtype.tsv",
        "r",
    ) as bench_file:
        bench_file.readline()
        data["wildtype"] = np.array([float(x) for x in split("\t", bench_file.readline()[0:-1])])

    with open(
        "DREAM4/Size "
        + str(is_size)
        + "/DREAM4 training data/insilico_size"
        + str(is_size)
        + "_"
        + str(net_id)
        + "/Bonus round/insilico_size"
        + str(is_size)
        + "_"
        + str(net_id)
        + "_dualknockouts_indexes.tsv",
        "r",
    ) as bench_file:
        bench_file.readline()

        if is_size == 10:
            n_dko = 5
        else:
            n_dko = 20

        data["dualKnockOutIndexes"] = []
        for _d in range(n_dko):
            data["dualKnockOutIndexes"].append(
                [int(x) for x in split("\t", bench_file.readline()[0:-1])]
            )
        data["dualKnockOutIndexes"] = np.array(data["dualKnockOutIndexes"])
    return data
