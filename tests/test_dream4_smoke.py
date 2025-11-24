import types

import numpy as np

import dream4 as dream_entry
from nn_lfit.experiment import CombinedRunResult, build_step_setup


def test_run_network_smoke_with_stubbed_training(tmp_path, monkeypatch):
    # Minimal DREAM4-like dataset with floats.
    def fake_load_dream4(is_size, net_id, drug_flag):
        return {
            "inputs": np.array([[0.1, 0.2], [0.2, 0.1]], dtype=float),
            "outputs": np.array([[0.2, 0.3], [0.3, 0.2]], dtype=float),
            "inlabels": np.array(["g1", "g2"]),
            "outlabels": np.array(["g1", "g2"]),
            "wildtype": np.array([0.5, 0.6]),
            "dualKnockOutIndexes": np.array([[1, 2]]),
            "type": "float",
        }

    monkeypatch.setattr(dream_entry, "load_dream4", fake_load_dream4)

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

    monkeypatch.setattr(dream_entry, "execute_combined_steps", fake_execute_combined_steps)
    monkeypatch.setattr(dream_entry, "execute_split_steps", lambda *a, **k: None)

    args = types.SimpleNamespace(
        net_ids=[1],
        is_size=100,
        train_size=1.0,
        dual_knock_out=0,
        comb_steps=["initialized+"],
        split_steps=[],
        name="smoke",
        verbose=0,
    )

    step_setup = build_step_setup(args.comb_steps, args.split_steps)
    dream_entry.run_experiments(args, step_setup)
