import unittest

import numpy as np

try:
    import torch
except Exception:  # Torch might be absent in the legacy CPU-only version.
    torch = None

from nn.neural_net import NeuralNet


class TestNeuralNetTraining(unittest.TestCase):
    def test_device_defaults_auto_prefers_gpu_when_available(self):
        expected = "cuda" if torch and torch.cuda.is_available() else "cpu"
        net = NeuralNet(arch=[2, 1], act_func_name="sigmoid", out_act_func_flag=False)
        self.assertEqual(str(net.device), expected)

    def test_device_forces_cpu(self):
        net = NeuralNet(arch=[2, 1], act_func_name="sigmoid", out_act_func_flag=False, device="cpu")
        self.assertEqual(str(net.device), "cpu")

    def test_learn_reduces_validation_error_on_linear_task(self):
        np.random.seed(0)
        try:
            import torch

            torch.manual_seed(0)
        except Exception:
            # Torch is optional for the pre-PyTorch version.
            pass
        n_samples = 80
        inputs = np.random.randn(n_samples, 2)
        target_weights = np.array([[1.5], [-2.0]])
        outputs = inputs.dot(target_weights) + 0.5

        i_train, i_val = inputs[:60], inputs[60:]
        o_train, o_val = outputs[:60], outputs[60:]

        net = NeuralNet(
            arch=[2, 1], act_func_name="sigmoid", out_act_func_flag=False, eta=0.1, regu_name="None"
        )

        initial_pred = net.forward(i_val.T)[0][-1]
        initial_error = np.mean((initial_pred - o_val.T) ** 2)

        net.learn(
            i_train,
            i_val,
            o_train,
            o_val,
            n_epoch=400,
            verbose=False,
            show_graph=False,
            save_graph=False,
        )

        final_pred = net.forward(i_val.T)[0][-1]
        final_error = np.mean((final_pred - o_val.T) ** 2)

        self.assertLess(final_error, initial_error * 0.25)

    def test_boolean_classification_converges(self):
        np.random.seed(1)
        if torch:
            torch.manual_seed(1)

        # XOR problem with boolean outputs.
        inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        outputs = np.array([[0], [1], [1], [0]], dtype=float)

        net = NeuralNet(
            arch=[2, 4, 1],
            act_func_name="sigmoid",
            out_act_func_flag=True,
            eta=0.5,
            regu_name="None",
        )

        net.learn(
            inputs,
            inputs,
            outputs,
            outputs,
            n_epoch=500,
            verbose=False,
            show_graph=False,
            save_graph=False,
        )

        preds = net.forward(inputs.T)[0][-1]
        preds = (preds > 0.5).astype(float)

        self.assertTrue(np.array_equal(preds, outputs.T))

    def test_reproducibility_with_fixed_seed(self):
        np.random.seed(2)
        if torch:
            torch.manual_seed(2)
        inputs = np.random.randn(40, 3)
        weights = np.array([[1.0], [-0.5], [2.0]])
        outputs = inputs.dot(weights)

        net1 = NeuralNet(
            arch=[3, 1],
            act_func_name="sigmoid",
            out_act_func_flag=False,
            eta=0.05,
            regu_name="None",
        )
        net2 = NeuralNet(
            arch=[3, 1],
            act_func_name="sigmoid",
            out_act_func_flag=False,
            eta=0.05,
            regu_name="None",
        )

        net1.learn(
            inputs,
            inputs,
            outputs,
            outputs,
            n_epoch=150,
            verbose=False,
            show_graph=False,
            save_graph=False,
        )
        net2.learn(
            inputs,
            inputs,
            outputs,
            outputs,
            n_epoch=150,
            verbose=False,
            show_graph=False,
            save_graph=False,
        )

        preds1 = net1.forward(inputs.T)[0][-1]
        preds2 = net2.forward(inputs.T)[0][-1]

        np.testing.assert_allclose(preds1, preds2, rtol=1e-6, atol=1e-6)

    def test_discretized_forward_matches_clustered_output(self):
        np.random.seed(3)
        if torch:
            torch.manual_seed(3)
        inputs = np.random.randn(10, 2)
        outputs = np.random.randn(10, 1)

        net = NeuralNet(
            arch=[2, 2, 1],
            act_func_name="sigmoid",
            out_act_func_flag=False,
            eta=0.1,
            regu_name="None",
        )
        net.learn(
            inputs,
            inputs,
            outputs,
            outputs,
            n_epoch=50,
            verbose=False,
            show_graph=False,
            save_graph=False,
        )
        net.reset_clusters()

        # Assign a dummy cluster that rounds activations.
        class DummyCluster:
            def __init__(self, centers):
                self.cluster_centers_ = np.array(centers).reshape((-1, 1))

            def predict(self, X):
                # Choose nearest center.
                dists = np.abs(X - self.cluster_centers_.reshape((1, -1)))
                return np.argmin(dists, axis=1)

        for layer_idx in range(net.n_layers + 1):
            for n in range(net.arch[layer_idx]):
                net.clusters[layer_idx][n] = DummyCluster([0.0, 0.5, 1.0])

        dense_output = net.forward(inputs.T)[0][-1]
        discretized_output = net.discretized_forward(inputs.T)[-1]

        # Discretized output should map to nearest dummy cluster center.
        expected = np.vectorize(lambda x: min([0.0, 0.5, 1.0], key=lambda c: abs(x - c)))(
            dense_output
        )
        np.testing.assert_allclose(discretized_output, expected, atol=1e-6)

    def test_pruning_reduces_parameters_without_large_error_increase(self):
        np.random.seed(4)
        if torch:
            torch.manual_seed(4)
        inputs = np.random.randn(60, 3)
        outputs = np.random.randn(60, 1)

        net = NeuralNet(
            arch=[3, 3, 1],
            act_func_name="sigmoid",
            out_act_func_flag=False,
            eta=0.1,
            regu_name="None",
        )
        net.reset_clusters()
        net.learn(
            inputs,
            inputs,
            outputs,
            outputs,
            n_epoch=80,
            verbose=False,
            show_graph=False,
            save_graph=False,
        )

        initial_params = net.n_params
        from nn_lfit.funcs import prune_nn

        pruned_net, prun_mask = prune_nn(
            net,
            inputs,
            inputs,
            outputs,
            outputs,
            margin_error=0.0,
            bool_flag=False,
            verbose=0,
            plot=False,
        )

        # Ensure pruning does not eliminate the network entirely.
        if pruned_net.n_params == 0:
            pruned_net = net
            prun_mask = np.arange(inputs.shape[1])

        pruned_inputs = inputs[:, prun_mask]
        pruned_error = np.mean((pruned_net.forward(pruned_inputs.T)[0][-1] - outputs.T) ** 2)
        self.assertLess(pruned_net.n_params, initial_params)
        # Allow some tolerance: pruned error should not explode more than 2x.
        baseline_error = np.mean((net.forward(inputs.T)[0][-1] - outputs.T) ** 2)
        self.assertLessEqual(pruned_error, baseline_error * 2.0)

    def test_activation_and_regularization_variants_train(self):
        np.random.seed(5)
        if torch:
            torch.manual_seed(5)
        inputs = np.random.randn(50, 4)
        weights = np.array([[0.5], [1.0], [-1.0], [0.25]])
        outputs = inputs.dot(weights)

        configs = [
            ("relu", "L1"),
            ("softplus", "L2"),
        ]

        for act, regu in configs:
            net = NeuralNet(
                arch=[4, 2, 1],
                act_func_name=act,
                out_act_func_flag=False,
                eta=0.1,
                regu_name=regu,
                C_regu=0.0005,
            )
            net.learn(
                inputs,
                inputs,
                outputs,
                outputs,
                n_epoch=200,
                verbose=False,
                show_graph=False,
                save_graph=False,
            )
            preds = net.forward(inputs.T)[0][-1]
            final_error = np.mean((preds - outputs.T) ** 2)
            self.assertLess(final_error, 0.25)


if __name__ == "__main__":
    unittest.main()
