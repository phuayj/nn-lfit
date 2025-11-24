import types

import numpy as np

import main as main_entry
from nn_lfit.experiment import CombinedRunResult, build_step_setup


def test_run_experiments_smoke_with_stubbed_training(tmp_path, monkeypatch):
    # Stub data loader to return a tiny boolean dataset.
    def fake_load_bench(name):
        return {
            "inputs": np.array([[0, 1], [1, 0]], dtype=float),
            "outputs": np.array([[1, 0], [0, 1]], dtype=float),
            "inlabels": np.array(["a", "b"]),
            "outlabels": np.array(["a", "b"]),
            "type": "bool",
        }

    monkeypatch.setattr(main_entry, "load_bench", fake_load_bench)

    # Stub combined steps to avoid expensive training.
    def fake_execute_combined_steps(*args, **kwargs):
        i_train, i_test = args[0], args[1]
        return CombinedRunResult(
            test_errors=np.array([0.1]),
            times=np.array([0.2]),
            neural_nets=["nn"],
            input_masks=[np.array([0, 1])],
            train_inputs=i_train,
            test_inputs=i_test,
            full_inputs=np.vstack([i_train, i_test]),
        )

    monkeypatch.setattr(main_entry, "execute_combined_steps", fake_execute_combined_steps)
    monkeypatch.setattr(main_entry, "execute_split_steps", lambda *a, **k: None)

    # Avoid writing into repo-level results directory.
    def fake_prepare_result_paths(name_results, black_box_flag):
        base = tmp_path / "results"
        paths = {
            "errors": str(base / "errors" / name_results),
            "times": str(base / "times" / name_results),
            "distrib": str(base / "distrib" / name_results),
            "dnf": str(base / "dnf" / name_results),
        }
        for p in paths.values():
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        return paths

    monkeypatch.setattr(main_entry, "prepare_result_paths", fake_prepare_result_paths)

    args = types.SimpleNamespace(
        benchmarks=["toy"],
        net_sizes=[0],
        train_sizes=[0.5],
        n_runs=1,
        black_box=0,
        comb_steps=["initialized+"],
        split_steps=[],
        name="smoke",
        verbose=0,
        primer_solver="mcb",
        primer_unsorted=0,
        primer_trim=0,
        primer_minz=0,
        primer_adapt=0,
        primer_dcalls=0,
        primer_search="lin",
    )

    step_setup = build_step_setup(args.comb_steps, args.split_steps)
    main_entry.run_experiments(
        args,
        step_setup,
        primer_options={
            "solver": args.primer_solver,
            "unsorted": False,
            "trim": args.primer_trim,
            "minz": False,
            "adapt": False,
            "dcalls": False,
            "search": args.primer_search,
            "verbose": 0,
        },
    )
