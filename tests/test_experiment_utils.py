import numpy as np

from nn_lfit import experiment


def test_build_step_setup_marks_result_indices():
    setup = experiment.build_step_setup(
        comb_steps=["initialized+", "constructed"],
        split_steps=["constructed+", "pruned+"],
    )

    assert setup.step_names_comb == ["initialized", "constructed"]
    assert setup.step_names_split == ["constructed", "pruned"]
    # result indices keep the order they are encountered across both stages
    assert list(setup.result_indices) == [0, 2, 3]
    assert setup.step_names_all == [
        "initialized_comb",
        "constructed_comb",
        "constructed_split",
        "pruned_split",
    ]


def test_split_dataset_all_training_is_seeded():
    rng = np.random.RandomState(0)
    inputs = rng.rand(6, 2)
    outputs = rng.rand(6, 1)

    i_train, i_test, o_train, o_test = experiment.split_dataset(
        inputs, outputs, train_size=1.0, seed=123
    )

    # All samples end up in the train split, deterministically ordered by seed.
    assert i_test.shape[0] == 0
    assert o_test.shape[0] == 0
    assert i_train.shape == inputs.shape
    # Seeded permutation should differ from identity ordering.
    assert not np.array_equal(i_train, inputs)


def test_select_net_size_filters_transitions():
    inputs = np.array(
        [
            [0, 1, 0],  # pruned because leading outputs are not all 1
            [1, 1, 1],
            [1, 1, 1],
        ]
    )
    outputs = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 1],
        ]
    )

    filtered_inputs, filtered_outputs, mask = experiment.select_net_size(
        inputs, outputs, net_size=2
    )

    # First transition is dropped; first column removed from inputs/outputs.
    assert filtered_inputs.shape == (2, 2)
    assert filtered_outputs.shape == (2, 2)
    assert mask.tolist() == [False, True, True]


def test_execute_combined_steps_slices_inputs(monkeypatch):
    def fake_run_nn_lfit(i_train, i_test, o_train, o_test, validation_size, **kwargs):
        # Return errors, nets, masks, times to mimic real contract.
        return (
            [0.1, 0.2],
            ["nn_a", "nn_b"],
            [np.array([0, 2]), np.array([0, 2])],
            [1.0, 2.0],
        )

    monkeypatch.setattr(experiment, "run_nn_lfit", fake_run_nn_lfit)

    i_train = np.arange(20).reshape(5, 4)
    i_test = np.arange(12).reshape(3, 4)
    o_train = np.ones((5, 1))
    o_test = np.ones((3, 1))
    full_inputs = np.arange(24).reshape(6, 4)

    step_setup = experiment.build_step_setup(["initialized+"], ["constructed"])
    result = experiment.execute_combined_steps(
        i_train,
        i_test,
        o_train,
        o_test,
        full_inputs,
        step_setup,
        validation_size=0.2,
        bool_flag=True,
        verbose=0,
    )

    assert result is not None
    # Only columns 0 and 2 are kept per fake mask.
    assert result.train_inputs.shape == (5, 2)
    assert result.test_inputs.shape == (3, 2)
    assert result.full_inputs.shape == (6, 2)
    np.testing.assert_array_equal(result.test_errors, np.array([0.1, 0.2]))
    np.testing.assert_array_equal(result.times, np.array([1.0, 2.0]))


def test_execute_split_steps_uses_output_masks(monkeypatch):
    calls = []

    def fake_run_nn_lfit(i_train, i_test, o_train, o_test, validation_size, **kwargs):
        # Record shapes passed to the stub.
        calls.append((i_train.shape, o_train.shape))
        n = len(kwargs["step_names_full"])
        errors = list(np.arange(n, dtype=float))
        times = list(np.arange(n, dtype=float))
        return errors, ["nn"], [np.array([True, False])], times

    class DummyNN:
        def __init__(self):
            self.removed = []

        def __deepcopy__(self, memo):
            # Reuse the same instance so we can observe mutations.
            return self

        def remove_neurons(self, masks):
            self.removed.append(masks)

    monkeypatch.setattr(experiment, "run_nn_lfit", fake_run_nn_lfit)

    i_train = np.ones((4, 3))
    i_test = np.ones((2, 3))
    outputs = np.ones((4, 2))
    o_train = np.ones((4, 2))
    o_test = np.ones((2, 2))
    base_nn = DummyNN()

    step_setup = experiment.build_step_setup(["initialized"], ["constructed+"])
    result = experiment.execute_split_steps(
        i_train,
        i_test,
        outputs,
        o_train,
        o_test,
        step_setup,
        validation_size=0.2,
        bool_flag=False,
        verbose=0,
        base_neural_net=base_nn,
    )

    assert result is not None
    # Two output variables -> two calls with one column removed each time.
    assert calls == [((4, 3), (4, 1)), ((4, 3), (4, 1))]
    # Base network cloned twice; each removes one output neuron.
    assert len(base_nn.removed) == 2
    np.testing.assert_array_equal(result.test_errors, np.array([0.0]))
    np.testing.assert_array_equal(result.times, np.array([0.0]))


def test_execute_combined_steps_no_combined_returns_none():
    step_setup = experiment.build_step_setup([], ["initialized"])
    result = experiment.execute_combined_steps(
        np.ones((2, 2)),
        np.ones((1, 2)),
        np.ones((2, 1)),
        np.ones((1, 1)),
        np.ones((3, 2)),
        step_setup,
        validation_size=0.2,
        bool_flag=True,
        verbose=0,
    )
    assert result is None


def test_execute_split_steps_no_split_returns_none():
    step_setup = experiment.build_step_setup(["initialized+"], [])
    result = experiment.execute_split_steps(
        np.ones((2, 2)),
        np.ones((1, 2)),
        np.ones((2, 1)),
        np.ones((2, 1)),
        np.ones((1, 1)),
        step_setup,
        validation_size=0.2,
        bool_flag=True,
        verbose=0,
        base_neural_net=None,
    )
    assert result is None


def test_build_output_masks_marks_single_columns():
    masks = experiment.build_output_masks(3)
    assert len(masks) == 3
    for i, mask in enumerate(masks):
        assert not mask[i]
        assert mask.sum() == 2
