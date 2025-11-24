"""
Neural Network
This code is a straigthforward and minimal implementation
of a feed-forward neural network.
"""

import logging
import sys
import time
from copy import deepcopy
from typing import List, Optional, Tuple, Union, Any

import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    from torch import Tensor
except ImportError as exc:  # Torch is a hard requirement for training.
    raise ImportError(
        "PyTorch is required to use nn.neural_net.NeuralNet. Install torch before importing this module."
    ) from exc

from .activations import relu, sigmoid, softmax, softplus, step

logger = logging.getLogger(__name__)


class NeuralNet:

    #############################
    ### Initialization
    #############################

    def __init__(
        self,
        arch: Optional[Union[List[int], np.ndarray]] = None,
        act_func_name: str = "sigmoid",
        out_act_func_flag: bool = False,
        eta: float = 0.1,
        regu_name: str = "None",
        C_regu: float = 0.01,
        device: str = "auto",
        seed: Optional[int] = 0,
    ):
        # Fix the seed for the random generators
        if seed is not None:
            np.random.seed(seed=seed)
            torch.manual_seed(seed)
        if arch is None:
            arch = [100]
        elif isinstance(arch, np.ndarray):
            arch = arch.tolist()
        else:
            arch = list(arch)
        """
            Initialize the neural network

            :param arch: the number of units per hidden layer
            :param act_func_name: the activation function name (sigmoid or relu)
            :param eta: the step-size of the gradient descent
            :regu_name: the regularization name
            :param C_regu:  the regularization parameter
            :param device: preferred torch device ('auto', 'cpu', or 'cuda')
            :param seed: RNG seed for deterministic initialization (None to keep global state)
            :type arch: list of int
            :type act_func_name: str
            :type eta: float
            :type regu_name: str
            :type C_regu: float
            :type device: str
            :type seed: int | None
            ...

            :Attributs
            :W: a list of weights for each hidden layer
            :B: a list of bias for each hidden layer
            :P: a list of mask for the weights
            :clusters: a list of clusters to discretize the output of each layer (default: None)
            :act_func: the activation function
            :n_params: the number of parameters
            :n_links: the number of links
            :n_layers: the number of layers (hiddens+output)
            :type W: list of ndarray
            :type B: list of ndarray
            :type P: list of ndarray
            :type act_func: function
            :type n_params: int
            :type n_links: int
            :type n_layers: int
            :type clusters: list of sklearn.cluster
        """

        self.device = self._resolve_device(device)

        self.W: List[Tensor] = []
        self.B: List[Tensor] = []
        self.P: List[Tensor] = []

        self.n_params = 0
        self.n_links = 0

        sigma = 1.0
        for i in range(np.size(arch) - 1):

            w = torch.randn((arch[i + 1], arch[i]), device=self.device) * (
                sigma / np.sqrt(arch[i])
            )
            self.W.append(w)
            self.P.append(torch.ones_like(w))

            b = torch.sum(w, dim=1, keepdim=True) / -2.0
            self.B.append(b)

            self.n_params += w.numel() + b.numel()

            self.n_links += torch.sum(self.P[i]).item()

        self.n_params = int(self.n_params)
        self.n_links = int(self.n_links)

        self.n_layers = len(self.W)

        self.act_func_name = act_func_name
        act_funcs_map = {
            "sigmoid": sigmoid,
            "relu": relu,
            "softplus": softplus,
            "step": step,
            "softmax": softmax,
        }
        self.act_func = act_funcs_map[act_func_name]
        self.out_act_func_flag = out_act_func_flag

        self.eta_start = eta
        self.eta = float(self.eta_start)
        self.arch = arch

        self.clusters: List[List[Any]] = []

        for _layer_idx in range(self.n_layers + 1):
            self.clusters.append([])

        self.regu_name = regu_name
        self.C_regu = C_regu

    def _resolve_device(self, device_choice: str) -> torch.device:
        """Resolve device preference; default to GPU when available."""
        if device_choice == "auto":
            device_choice = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(device_choice)

    def _to_tensor(self, arr: Union[np.ndarray, Tensor], requires_grad: bool = False) -> Tensor:
        """Convert incoming arrays/tensors to float32 tensors on the configured device."""
        if isinstance(arr, torch.Tensor):
            tensor = arr.detach().clone().to(self.device, dtype=torch.float32)
        else:
            tensor = torch.tensor(arr, dtype=torch.float32, device=self.device)
        tensor.requires_grad = requires_grad
        return tensor

    #############################
    ## Printing function
    #############################
    def __str__(self) -> str:
        s = "Description of the neural network\n"
        s += "----------\n"
        s += "Learning algorithm: Back propagation\n"
        s += "Initial step-size: " + str(self.eta) + "\n"
        s += "Network Architecture: " + str(self.arch) + "\n"
        s += "Number of parameters: " + str(self.n_params) + "\n"
        s += "Activation: " + self.act_func_name + "\n"
        s += "Regularization: " + self.regu_name + "\n"
        if self.regu_name != "None":
            s += "Regularization factor: " + str(self.C_regu) + "\n"
        s += "----------"
        return s

    #############################
    ### Manipulation functions
    #############################

    def update_settings(self):
        """
        Update the settings: n_layers, n_params, n_links, arch.
        """
        self.n_layers = len(self.W)

        self.n_params = 0
        self.n_links = 0
        for i in range(self.n_layers):
            self.n_params += torch.sum(self.P[i]).item() + self.B[i].numel()
            self.n_links += torch.sum(self.P[i]).item()

        self.n_params = int(self.n_params)
        self.n_links = int(self.n_links)

        self.arch = [self.W[i].shape[1] for i in range(self.n_layers)] + [
            self.W[self.n_layers - 1].shape[0]
        ]

    def reset_clusters(self):
        """
        Reset the clusters.
        """
        self.clusters = []
        for layer_idx in range(self.n_layers + 1):
            self.clusters.append([])
            for _n in range(self.arch[layer_idx]):
                self.clusters[layer_idx].append("None")

    def set_weights(
        self,
        W: List[Union[np.ndarray, Tensor]],
        B: List[Union[np.ndarray, Tensor]],
        P: Union[str, List[Union[np.ndarray, Tensor]]] = "None",
        clusters: Union[str, List[List[Any]]] = "None",
    ):
        """
        Set the parameters: if no P and/or clusters in input -> reset P and/or clusters
        """
        self.W = [self._to_tensor(w) for w in deepcopy(W)]
        self.B = [self._to_tensor(b) for b in deepcopy(B)]
        self.n_layers = len(self.W)

        if isinstance(P, str) and P == "None":
            self.P = [torch.ones_like(w) for w in self.W]
        else:
            self.P = [self._to_tensor(p) for p in deepcopy(P)]  # type: ignore

        self.update_settings()

        if isinstance(clusters, str) and clusters == "None":
            self.reset_clusters()
        else:
            self.clusters = deepcopy(clusters)  # type: ignore


    def add_neurons(self, neurons: List[int]):
        """
        Add neurons to the specified layers and extend the parameters.

        :param neurons: number of neurons to add on each layer.
        :type neurons: list of int
        """

        for i in range(self.n_layers):

            scale = torch.std(self.W[i])

            if scale <= 0:
                scale = torch.abs(torch.mean(self.W[i]))

            w = torch.randn(
                (
                    self.W[i].shape[0] + neurons[i + 1],
                    self.W[i].shape[1] + neurons[i],
                ),
                device=self.device,
            ) * scale
            b = torch.sum(w, dim=1, keepdim=True) / -2.0

            w[0 : self.W[i].shape[0], 0 : self.W[i].shape[1]] = self.W[i]
            b[0 : len(self.B[i])] = self.B[i]

            self.W.pop(i)
            self.W.insert(i, w)
            self.P.pop(i)
            self.P.insert(i, torch.ones_like(w))
            self.B.pop(i)
            self.B.insert(i, b)

        for layer_idx in range(self.n_layers + 1):
            for _n in range(neurons[layer_idx]):
                self.clusters[layer_idx].append("None")

        self.update_settings()

    def _delete_indices(self, tensor: Tensor, indices: Union[List[int], np.ndarray], dim: int) -> Tensor:
        """Remove the given indices along dimension dim from a tensor."""
        if tensor.numel() == 0:
            return tensor
        if isinstance(indices, np.ndarray):
            indices = indices.tolist()
        if len(indices) == 0:
            return tensor
        mask = torch.ones(tensor.size(dim), dtype=torch.bool, device=tensor.device)
        mask[torch.tensor(indices, device=tensor.device, dtype=torch.long)] = False
        keep_indices = torch.nonzero(mask, as_tuple=True)[0]
        return torch.index_select(tensor, dim, keep_indices)

    def remove_neurons(self, neurons: List[Union[List[int], np.ndarray]]):
        """
        Remove specified neurons on specified layers and remove corresponding parameters.

        :param neurons: indices of the neurons to remove on each layer
        :type neurons: list of ndarray of int
        """
        for i in range(self.n_layers):
            left_indices = neurons[i] if isinstance(neurons[i], (list, np.ndarray)) else []
            right_indices = neurons[i + 1] if isinstance(neurons[i + 1], (list, np.ndarray)) else []

            self.W[i] = self._delete_indices(self.W[i], left_indices, dim=1)
            self.P[i] = self._delete_indices(self.P[i], left_indices, dim=1)

            self.W[i] = self._delete_indices(self.W[i], right_indices, dim=0)
            self.P[i] = self._delete_indices(self.P[i], right_indices, dim=0)

            self.B[i] = self._delete_indices(self.B[i], right_indices, dim=0)

        for layer_idx in range(self.n_layers + 1):
            indices = set(neurons[layer_idx]) if isinstance(neurons[layer_idx], (list, np.ndarray)) else set()
            self.clusters[layer_idx] = [c for idx, c in enumerate(self.clusters[layer_idx]) if idx not in indices]

        self.update_settings()

    def remove_useless_neurons(self) -> np.ndarray:
        """
        Remove neurons with no connections either to the left or to the right. Except for output neurons.

        :return rm: mask to apply on input data in case inputs neurons were removed.
        :rtype rm: ndarray of int
        """
        for layer_idx in range(self.n_layers):

            empty_nodes = torch.where(torch.sum(self.P[layer_idx], dim=0) == 0)[0].cpu().numpy()
            list_nodes: List[Union[List[int], np.ndarray]] = [[]] * (self.n_layers + 1)
            list_nodes[layer_idx] = empty_nodes
            self.remove_neurons(list_nodes)

            if layer_idx == 0:
                rm = np.copy(empty_nodes)

            else:
                empty_nodes = torch.where(torch.sum(self.P[layer_idx - 1], dim=1) == 0)[0].cpu().numpy()
                for i in range(len(empty_nodes)):
                    n = empty_nodes[i]
                    self.B[layer_idx] += (
                        self.W[layer_idx][:, n] * self.P[layer_idx][:, n]
                    ).reshape(self.B[layer_idx].shape) * self._torch_activation(self.B[layer_idx - 1][n])

                list_nodes = [[]] * (self.n_layers + 1)
                list_nodes[layer_idx] = empty_nodes
                self.remove_neurons(list_nodes)
        return rm

    def prune_weights(self, layer_idx: int, perc: float):
        """
        Prune small weights connected to a specific layer.

        :param layer_idx: layer the weights are connected to.
        :param perc: percentile under which weights are pruned.
        :type layer_idx: int
        :type perc: float (0=<perc=<1)
        """
        # WARNING: ONLY WORKS FOR ONE HIDDEN LAYER!!!

        eff = torch.abs(torch.einsum("ij,ki->jik", self.W[0] * self.P[0], self.W[1] * self.P[1]))

        if layer_idx == 0:
            axis = 2
        elif layer_idx == 1:
            axis = 0

        max_eff = torch.amax(eff, dim=axis).T

        non_zero = max_eff[max_eff != 0]
        if non_zero.numel() == 0:
            return
        percentile = torch.quantile(non_zero, torch.tensor(perc, device=self.device))

        self.P[layer_idx][max_eff <= percentile] = 0

        self.update_settings()

    def set_neuron_cluster(self, neuron: Tuple[int, int], cluster: Any):
        """
        Set the cluster of a specified neuron.

        :param neuron: coordinates of the neuron (layer,indice)
        :param cluster: cluster to set
        :type neuron: tuple of 2 int
        :type cluster: sklearn.cluster
        """
        self.clusters[neuron[0]][neuron[1]] = cluster

    #############################
    ### Core functions
    #############################

    def forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Perform the forward propagation using torch tensors internally but returning numpy arrays.
        """

        Y_torch: List[Tensor] = [self._to_tensor(X)]
        Yp_torch: List[Tensor] = []
        for layer_idx in range(self.n_layers):
            z = torch.matmul(self.W[layer_idx] * self.P[layer_idx], Y_torch[layer_idx]) + self.B[layer_idx]
            if layer_idx == self.n_layers - 1 and not self.out_act_func_flag:
                y = z
            else:
                y, yp = self._torch_activation_with_grad(z)
                Yp_torch.append(yp)
            Y_torch.append(y)

        return self._to_numpy(Y_torch), self._to_numpy(Yp_torch)

    def discretized_forward(self, X: np.ndarray) -> List[np.ndarray]:
        """
        Perform the forward propagation using clusters to discretize neurons outputs.
        """

        Y: List[Tensor] = []
        current = self._to_tensor(X)

        for layer_idx in range(self.n_layers + 1):
            if layer_idx == 0:
                y = current
            else:
                z = (
                    torch.matmul(self.W[layer_idx - 1] * self.P[layer_idx - 1], current)
                    + self.B[layer_idx - 1]
                )
                if layer_idx == self.n_layers and not self.out_act_func_flag:
                    y = z
                else:
                    y, _ = self._torch_activation_with_grad(z)

            y = self._apply_clusters(y, layer_idx)
            current = y
            Y.append(y)

        return self._to_numpy(Y)

    def backward(self, error: np.ndarray, Yp: List[np.ndarray]) -> List[np.ndarray]:
        """
        Perform the backward propagation using torch tensors.
        """
        error_t = self._to_tensor(error)
        Yp_torch = [self._to_tensor(yp) for yp in Yp]

        if self.out_act_func_flag and Yp_torch:
            gradB: List[Tensor] = [error_t * Yp_torch[self.n_layers - 1]]
        else:
            gradB = [error_t]
        for layer_idx in range(self.n_layers - 2, -1, -1):
            gradB.insert(
                0,
                torch.matmul(
                    (self.W[layer_idx + 1].T * self.P[layer_idx + 1].T),
                    gradB[0],
                )
                * Yp_torch[layer_idx],
            )

        return self._to_numpy(gradB)

    def update(self, batch_size: int, gradB: List[np.ndarray], Y: List[np.ndarray]):
        """
        Perform the update of the parameters using torch tensors.
        """

        gradB_t = [self._to_tensor(g) for g in gradB]
        Y_t = [self._to_tensor(y) for y in Y]

        for layer_idx in range(self.n_layers):
            if self.regu_name == "L2":
                grad_w = (
                    torch.matmul(gradB_t[layer_idx], Y_t[layer_idx].transpose(0, 1))
                    / (batch_size + 0.0)
                    + self.C_regu * self.W[layer_idx]
                )
                grad_b = (
                    torch.sum(gradB_t[layer_idx], dim=1, keepdim=True) / (batch_size + 0.0)
                    + self.C_regu * self.B[layer_idx]
                )
            elif self.regu_name == "L1":
                grad_w = torch.matmul(gradB_t[layer_idx], Y_t[layer_idx].transpose(0, 1)) / (
                    batch_size + 0.0
                ) + self.C_regu * torch.sign(self.W[layer_idx])
                grad_b = torch.sum(gradB_t[layer_idx], dim=1, keepdim=True) / (
                    batch_size + 0.0
                ) + self.C_regu * torch.sign(self.B[layer_idx])
            else:
                grad_w = torch.matmul(gradB_t[layer_idx], Y_t[layer_idx].transpose(0, 1)) / (
                    batch_size + 0.0
                )
                grad_b = torch.sum(gradB_t[layer_idx], dim=1, keepdim=True) / (batch_size + 0.0)

            self.W[layer_idx] = self.W[layer_idx] - self.eta * grad_w
            self.B[layer_idx] = self.B[layer_idx] - self.eta * grad_b

    #############################
    ### Learning process
    #############################

    def learn(
        self,
        i_train: np.ndarray,
        i_validation: np.ndarray,
        o_train: np.ndarray,
        o_validation: np.ndarray,
        n_epoch: int = 10000,
        stop_threshold: float = 1e-7,
        stop_tau_thresh: int = 10,
        stop_tau_error: float = 100e8,
        bench_name: str = "unknown",
        var_names: Union[str, List[str]] = "unknown",
        verbose: bool = False,
        show_graph: bool = False,
        save_graph: bool = False,
    ) -> int:

        n_ivar = i_train.shape[1]

        n_trans_train = i_train.shape[0]
        n_trans_validation = i_validation.shape[0]

        errors_train = []
        errors_validation = []

        if verbose:
            logger.info("epoch time error_train error_validation eta")

        tau_thresh = 0
        cumul_time = 0.0
        best_mean_error = np.inf
        prev_mean_error = np.inf

        X_train = torch.tensor(i_train.T, dtype=torch.float32, device=self.device)
        X_val = torch.tensor(i_validation.T, dtype=torch.float32, device=self.device)
        y_train = torch.tensor(o_train.T, dtype=torch.float32, device=self.device)
        y_val = torch.tensor(o_validation.T, dtype=torch.float32, device=self.device)

        W_tensors, B_tensors = self._build_torch_params()
        P_tensors = [p.detach().clone().to(self.device, dtype=torch.float32) for p in self.P]

        params = []
        for w, b in zip(W_tensors, B_tensors):
            params.append(w)
            params.append(b)

        optimizer = torch.optim.SGD(params, lr=self.eta)

        best_W_state = [w.detach().clone() for w in W_tensors]
        best_B_state = [b.detach().clone() for b in B_tensors]

        i = 0
        while i != n_epoch and tau_thresh != stop_tau_thresh:
            prev_time = time.perf_counter()

            optimizer.zero_grad()
            train_pred = self._torch_forward(X_train, W_tensors, B_tensors, P_tensors)
            train_loss = torch.mean((train_pred - y_train) ** 2)
            reg_loss = self._regularization_loss(W_tensors, B_tensors, P_tensors)
            total_loss = train_loss + reg_loss
            total_loss.backward()
            optimizer.step()

            with torch.no_grad():
                train_pred_eval = self._torch_forward(X_train, W_tensors, B_tensors, P_tensors)
                val_pred_eval = self._torch_forward(X_val, W_tensors, B_tensors, P_tensors)

                derror_train = train_pred_eval - y_train
                derror_validation = val_pred_eval - y_val

                if show_graph or save_graph:
                    # Preserve full error vectors only when plotting.
                    err_train_vec = torch.sqrt(torch.sum(derror_train * derror_train, dim=1)) / (
                        n_trans_train + 0.0
                    )
                    err_val_vec = torch.sqrt(
                        torch.sum(derror_validation * derror_validation, dim=1)
                    ) / (n_trans_validation + 0.0)
                    errors_train.append(err_train_vec.cpu().numpy())
                    errors_validation.append(err_val_vec.cpu().numpy())
                    mean_error_train = torch.mean(err_train_vec).item()
                    mean_error_validation = torch.mean(err_val_vec).item()
                else:
                    # Avoid expensive CPU transfers when not plotting.
                    mean_error_validation = (
                        torch.mean(
                            torch.sqrt(torch.sum(derror_validation * derror_validation, dim=1))
                        )
                        .div(n_trans_validation + 0.0)
                        .item()
                    )
                    if verbose:
                        mean_error_train = (
                            torch.mean(torch.sqrt(torch.sum(derror_train * derror_train, dim=1)))
                            .div(n_trans_train + 0.0)
                            .item()
                        )

            if i > 0:
                if mean_error_validation > best_mean_error:
                    for w, best_w in zip(W_tensors, best_W_state):
                        w.data.copy_(best_w)
                    for b, best_b in zip(B_tensors, best_B_state):
                        b.data.copy_(best_b)
                    self.eta *= 0.95
                else:
                    best_mean_error = mean_error_validation
                    best_W_state = [w.detach().clone() for w in W_tensors]
                    best_B_state = [b.detach().clone() for b in B_tensors]
                    self.eta *= 1.01

                for group in optimizer.param_groups:
                    group["lr"] = self.eta
            else:
                best_mean_error = mean_error_validation

            if (i % 10 == 0) and (verbose):
                curr_time = time.perf_counter()
                cumul_time += curr_time - prev_time

                result_line = (
                    str(i)
                    + " "
                    + str(cumul_time)
                    + " "
                    + str(mean_error_train if verbose else 0)
                    + " "
                    + str(mean_error_validation)
                    + " "
                    + str(self.eta)
                )

                logger.info(result_line)

            if (
                mean_error_validation > prev_mean_error - stop_threshold
                and mean_error_validation < prev_mean_error + stop_threshold
            ):
                tau_thresh += 1
            else:
                tau_thresh = 0
            prev_mean_error = mean_error_validation

            i += 1

            sys.stdout.flush()

        self.eta = float(self.eta_start)

        self.set_weights(
            best_W_state,
            best_B_state,
            self.P,
            self.clusters,
        )

        if save_graph or show_graph:
            if isinstance(var_names, str) and var_names == "unknown":
                var_names = ["var" + str(n) for n in range(1, n_ivar + 1)]

            plt.plot(
                range(i),
                errors_train,
                label="training error, min: " + str(np.amin(errors_train) * 100) + "%",
            )
            plt.plot(
                range(i),
                errors_validation,
                label="validation error, min: "
                + str(np.amin(errors_validation) * 100)
                + "%  at epoch "
                + str(np.argmin(errors_validation)),
            )
            plt.legend()

            if save_graph:
                plt.savefig("results/" + str(self.arch) + ".png")
            else:
                plt.show()

            plt.close()

        return 1

    #############################
    ### Torch helpers
    #############################

    def _torch_activation(self, z: Tensor) -> Tensor:
        return self._torch_activation_with_grad(z)[0]

    def _torch_activation_with_grad(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Return activation and element-wise derivative for the configured activation."""
        if self.act_func_name == "sigmoid":
            y = torch.sigmoid(z)
            yp = y * (1 - y)
        elif self.act_func_name == "relu":
            y = torch.relu(z)
            yp = (z > 0).float()
        elif self.act_func_name == "softplus":
            y = torch.nn.functional.softplus(z)
            yp = torch.sigmoid(z)
        elif self.act_func_name == "softmax":
            y = torch.nn.functional.softmax(z, dim=0)
            yp = y * (1 - y)
        elif self.act_func_name == "step":
            y = (z >= 0.5).float()
            yp = torch.zeros_like(z)
        else:
            y = torch.sigmoid(z)
            yp = y * (1 - y)
        return y, yp

    def _apply_clusters(self, activations: Tensor, layer_idx: int) -> Tensor:
        """Map activations to cluster centers when clusters are defined."""
        if not self.clusters or len(self.clusters[layer_idx]) == 0:
            return activations
        y = activations.clone()
        for j in range(self.arch[layer_idx]):
            cluster = self.clusters[layer_idx][j]
            if cluster == "None":
                continue
            act = y[j, :].detach().cpu().numpy().reshape((-1, 1))
            mapped = (
                cluster.cluster_centers_[cluster.predict(act)]
                .reshape(y[j, :].shape)
            )
            y[j, :] = torch.tensor(mapped, dtype=y.dtype, device=self.device)
        return y

    def _torch_forward(
        self,
        X: torch.Tensor,
        W_tensors: List[torch.Tensor],
        B_tensors: List[torch.Tensor],
        P_tensors: List[torch.Tensor],
    ) -> torch.Tensor:
        y = X
        for layer_idx in range(len(W_tensors)):
            z = torch.matmul(W_tensors[layer_idx] * P_tensors[layer_idx], y) + B_tensors[layer_idx]
            if layer_idx == len(W_tensors) - 1 and not self.out_act_func_flag:
                y = z
            else:
                y = self._torch_activation(z)
        return y

    def _build_torch_params(self) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        W_tensors = [self._to_tensor(w, requires_grad=True) for w in self.W]
        B_tensors = [self._to_tensor(b, requires_grad=True) for b in self.B]
        return W_tensors, B_tensors

    def _regularization_loss(
        self,
        W_tensors: List[torch.Tensor],
        B_tensors: List[torch.Tensor],
        P_tensors: List[torch.Tensor],
    ) -> torch.Tensor:
        if self.regu_name == "None":
            return W_tensors[0].new_zeros(())

        reg_loss = W_tensors[0].new_zeros(())
        for w, p in zip(W_tensors, P_tensors):
            masked_w = w * p
            if self.regu_name == "L2":
                reg_loss = reg_loss + torch.sum(masked_w * masked_w)
            elif self.regu_name == "L1":
                reg_loss = reg_loss + torch.sum(torch.abs(masked_w))
        for b in B_tensors:
            if self.regu_name == "L2":
                reg_loss = reg_loss + torch.sum(b * b)
            elif self.regu_name == "L1":
                reg_loss = reg_loss + torch.sum(torch.abs(b))

        return self.C_regu * reg_loss

    def _to_numpy(self, tensors: List[torch.Tensor]) -> List[np.ndarray]:
        return [t.detach().cpu().numpy() for t in tensors]
