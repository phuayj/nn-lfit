"""
NN-LFIT - Learning From Interpretation Transitions using Neural Networks

This code is an implementation of NN-LFIT
"""

import itertools
import logging
from copy import deepcopy
from time import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

from nn.activations import step
from nn.neural_net import NeuralNet

logger = logging.getLogger(__name__)

# from NN_LFIT_funcs import *


def run_nn_lfit(
    i_train,
    i_test,
    o_train,
    o_test,
    validation_size=0.2,
    neuralNet=0,
    step_names_full=None,
    bool_flag=False,
    verbose=0,
    plot=False,
):
    """
    Run the NN-LFIT algorithm

    :param i_train: train inputs
    :param i_test: test inputs
    :param o_train: train outputs
    :param o_test: test outputs
    :param validation_size: validation set ratio over the train set
    :param neuralNet: current NN to be processed
    :param step_names_full: names of NN-LFIT steps to process sorted by order of processing
    :param boolFlag: boolean variables flag
    :param verbose: degree of verbose
    :param plot: plot flag
    :type {i_train,o_train,i_test,o_test}: ndarray
    :type validation_size: float
    :type neuralNet: NeuralNet (or anything if first_step = 'initialized')
    :type step_names_full: list of str (step_name must be chosen in {'initialized_*_*_...','constructed_*_*_...','pruned_*_*_...','discretized_*_*_...'})
    :type boolFlag: bool
    :type verbose: int
    :type plot: bool
    :shape {i_train,o_train,i_test,o_test}: (transitions number, variables number)

    :return test_errors: test errors on each step of the algorithm
    :return neuralNets: NN at each step of the algorithm
    :return data_inmasks: input mask at each step of the algorithm
    :rtype test_errors: list of float
    :rtype neuralNets: list of NeuralNet
    :rtype data_inmasks: list of ndarray
    """
    #############################
    ### Dataset Handling
    #############################

    ### Separate train/validation/test datasets
    i_train, i_validation, o_train, o_validation = train_test_split(
        i_train, o_train, test_size=validation_size, random_state=0
    )

    #############################
    ### Neural Network parameters
    #############################

    ### Activation function
    # act_func_name = 'relu'
    act_func_name = "sigmoid"

    ### Optimization parameters
    eta = 0.1
    regu_name = "L2"
    C_regu = 0.0001

    #############################
    ### Lists handling ##########
    #############################

    ### Initialize the data inmasks
    data_inmasks = []
    data_inmask = np.array(range(i_train.shape[1]))

    # Initialize result lists
    test_errors = []
    neuralNets = []
    times = []

    # Extract step names
    if step_names_full is None:
        step_names_full = ["initialized", "constructed", "pruned", "discretized"]
    step_names_full = deepcopy(step_names_full)
    step_names = deepcopy([step_name_full.split("_")[0] for step_name_full in step_names_full])

    # if there is at least one step to process
    if len(step_names) > 0:
        while True:
            tic = time()
            #############################
            ### Initialization process
            #############################
            if step_names[0] == "initialized":
                if verbose > 0:
                    logger.info("Processing initialization step...")

                neuralNet = initialize_nn(
                    i_train,
                    i_validation,
                    o_train,
                    o_validation,
                    act_func_name=act_func_name,
                    eta=eta,
                    regu_name=regu_name,
                    C_regu=C_regu,
                    bool_flag=bool_flag,
                    verbose=verbose - 1,
                    plot=plot,
                )

            #############################
            ### Constructive algorithm
            #############################

            elif step_names[0] == "constructed":
                if verbose > 0:
                    logger.info("Processing construction step...")

                neuralNet = construct_nn(
                    neuralNet,
                    i_train,
                    i_validation,
                    o_train,
                    o_validation,
                    bool_flag=bool_flag,
                    verbose=verbose - 1,
                    plot=plot,
                )

            #############################
            ### Pruning step
            #############################
            elif step_names[0] == "pruned":
                if verbose > 0:
                    logger.info("Processing pruning...")

                neuralNet, prun_data_mask_in = prune_nn(
                    neuralNet,
                    i_train,
                    i_validation,
                    o_train,
                    o_validation,
                    margin_error=0,
                    bool_flag=bool_flag,
                    verbose=verbose - 1,
                    plot=plot,
                )

                # update the data inmask
                data_inmask = data_inmask[prun_data_mask_in]

                # update the data sets in regard of the new NN architecture
                i_train = np.copy(i_train[:, data_inmask])
                i_validation = np.copy(i_validation[:, data_inmask])
                i_test = np.copy(i_test[:, data_inmask])

            #############################
            ### Discretization step
            #############################
            elif step_names[0] == "discretized":
                if verbose > 0:
                    logger.info("Processing discretization step...")

                neuralNet = discretize_nn(
                    neuralNet,
                    i_train,
                    i_validation,
                    o_train,
                    o_validation,
                    margin_error=0,
                    bool_flag=bool_flag,
                    verbose=verbose - 1,
                    plot=plot,
                )

            else:
                logger.error("Error: no step named %s", step_names[0])
                break

            toc = time()
            # Compute test error

            if i_test.shape[0] > 0:
                error = compute_mse(
                    neuralNet,
                    i_test,
                    o_test,
                    discFlag=step_names[0] == "discretized",
                    bool_flag=bool_flag,
                )
                if verbose > 0:
                    logger.info("Test MSE: %0.3f", error)
            else:
                error = compute_mse(
                    neuralNet,
                    i_validation,
                    o_validation,
                    discFlag=step_names[0] == "discretized",
                    bool_flag=bool_flag,
                )
                if verbose > 0:
                    logger.info("Validation MSE: %0.3f", error)

            # Add results to the lists
            test_errors.append(error)
            data_inmasks.append(data_inmask)
            neuralNets.append(neuralNet)
            times.append(toc - tic)

            # deepcopy the NN to avoid conflicts during further modifications
            neuralNet = deepcopy(neuralNet)

            # update the list of steps remaining
            step_names.pop(0)
            step_names_full.pop(0)

            # if there is no more step to process
            if len(step_names) == 0:
                # exit the loop
                break

    return test_errors, neuralNets, data_inmasks, times


def compute_mse(nn, inputs, outputs, discFlag, bool_flag):
    if discFlag:
        y = nn.discretized_forward(inputs.T)[-1]
    else:
        y = nn.forward(inputs.T)[0][-1]

    if bool_flag:
        derror = step(y) - outputs.T
    else:
        derror = y - outputs.T

    mse = np.sum(np.sum(derror * derror, axis=1)) / (derror.shape[1] + 0.0)

    return mse


def initialize_nn(
    i_train,
    i_validation,
    o_train,
    o_validation,
    init_n_hidden=1,
    stop_tau=5,
    act_func_name="sigmoid",
    eta=0.1,
    regu_name="L2",
    C_regu=0.0001,
    bool_flag=False,
    verbose=0,
    plot=False,
):
    """
    Run the NN-LFIT initialization step

    :param i_train: train inputs
    :param i_validation: validation inputs
    :param o_train: train outputs
    :param o_validation: validation outputs
    :param init_n_hidden: number of hidden neurons to start with
    :param stop_tau: number of epochs without improvement to wait before stopping the initialization
    :param act_func_name: the activation function name (sigmoid or relu)
    :param eta: the step-size of the gradient descent
    :param regu_name: the regularization name
    :param C_regu:  the regularization parameter
    :param boolFlag: boolean variables flag
    :param verbose: degree of verbose
    :param plot: plot flag
    :type {i_train,o_train,i_validation,o_validation}: ndarray
    :type init_n_hidden: int
    :type stop_tau: int
    :type act_func_name: str
    :type eta: float
    :type regu_name: str
    :type C_regu: float
    :type boolFlag: bool
    :type verbose: int
    :type plot: bool
    :shape {i_train,o_train,i_validation,o_validation}: (transitions number, variables number)

    :return nn: initialized NN
    :rtype bb: NeuralNet
    """

    n_invar = i_train.shape[1]
    n_outvar = o_train.shape[1]

    n_hidden = np.copy(init_n_hidden)

    errors = []

    tau = 0

    if verbose > 0:
        logger.info("NN initialization...")

    while n_hidden < n_invar * 2 and tau != stop_tau:

        # Create new NN
        nn_arch = np.array([n_invar] + [n_hidden] + [n_outvar])  # new architecture
        nn = NeuralNet(
            arch=nn_arch,
            act_func_name=act_func_name,
            out_act_func_flag=bool_flag,
            eta=eta,
            regu_name=regu_name,
            C_regu=C_regu,
        )  # new NN
        # Train NN
        nn.learn(i_train, i_validation, o_train, o_validation)
        error = compute_mse(nn, i_validation, o_validation, discFlag=False, bool_flag=bool_flag)
        errors.append(error)

        if verbose > 0:
            logger.info("Architecture:\n%s", nn.arch)
            logger.info("Validation MSE: %0.3f", error)

        if n_hidden == init_n_hidden:
            best_error = np.copy(error)
            best_n_hidden = np.copy(n_hidden)
            best_W = deepcopy(nn.W)
            best_B = deepcopy(nn.B)

        else:
            # if better performance...
            if error < best_error:
                # save the NN architecture and parameters
                best_error = np.copy(error)
                best_n_hidden = np.copy(n_hidden)
                best_W = deepcopy(nn.W)
                best_B = deepcopy(nn.B)
                # reset tau
                tau = 0
                # if no errors on the validation set
                if error == 0:
                    # stop construction step
                    break
            else:
                # inc tau
                tau += 1

        # inc number of hidden neurons for the next NN
        n_hidden += 1

    if plot:
        plt.plot(
            [init_n_hidden + n for n in range(len(errors))],
            errors,
            label=f"validation MSE, min: {best_error:0.3f} for n_hidden {best_n_hidden}",
        )
        plt.legend()
        plt.show()

    # recover the NN with best performance
    nn.set_weights(deepcopy(best_W), deepcopy(best_B))

    if verbose > 0:
        logger.info("Best initialization architecture found!")
        logger.info("%s", nn)
        logger.info("Processing initialization improvement...")

    nn.learn(i_train, i_validation, o_train, o_validation)
    error = compute_mse(nn, i_validation, o_validation, discFlag=False, bool_flag=bool_flag)

    if verbose > 0:
        logger.info("Validation MSE: %0.3f", error)

    return nn


def construct_nn(
    neuralNet,
    i_train,
    i_validation,
    o_train,
    o_validation,
    stop_tau=10,
    bool_flag=False,
    verbose=0,
    plot=False,
):
    """
    Run the NN-LFIT construction step

    :param neuralNet: NN to improve
    :param i_train: train inputs
    :param i_validation: validation inputs
    :param o_train: train outputs
    :param o_validation: validation outputs
    :param stop_tau: number of epochs without improvement to wait before stopping the initialization
    :param boolFlag: boolean variables flag
    :param verbose: degree of verbose
    :param plot: plot flag
    :type neuralNet: NeuralNet
    :type {i_train,o_train,i_validation,o_validation}: ndarray
    :type neuralNet: NeuralNet (or anything if first_step = 'initialized')
    :type stop_tau: int
    :type boolFlag: bool
    :type verbose: int
    :type plot: bool
    :shape {i_train,o_train,i_validation,o_validation}: (transitions number, variables number)

    :return nn: constructed NN
    :rtype bb: NeuralNet
    """

    nn = deepcopy(neuralNet)
    errors = []
    nn.learn(i_train, i_validation, o_train, o_validation)
    error = compute_mse(nn, i_validation, o_validation, discFlag=False, bool_flag=bool_flag)

    best_error = np.copy(error)
    best_W = deepcopy(nn.W)
    best_B = deepcopy(nn.B)

    start = np.copy(nn.arch[1])
    # best_size = np.copy(nn.arch[1])

    tau = 0

    i = 0

    if verbose > 0:
        logger.info("Constructing NN...")
    while i < 1000 and tau != stop_tau:

        nn.add_neurons([0, 1, 0])

        nn.learn(i_train, i_validation, o_train, o_validation)
        error = compute_mse(nn, i_validation, o_validation, discFlag=False, bool_flag=bool_flag)
        errors.append(error)
        if verbose > 0:
            logger.info("Architecture:\n%s", nn.arch)
            logger.info("Validation MSE: %0.3f", error)

        if error < best_error:
            best_error = np.copy(error)
            best_W = deepcopy(nn.W)
            best_B = deepcopy(nn.B)
            tau = 0
        else:
            tau += 1

        if best_error == 0:
            break
        i += 1

    nn.set_weights(deepcopy(best_W), deepcopy(best_B))

    if verbose > 0:
        logger.info("Best architecture architecture found!")
        logger.info("%s", nn)

    if plot:
        plt.plot([start + n for n in range(len(errors))], errors, "x")
        plt.title(
            f"Const. alg., min validation error: {best_error:0.3f} with {nn.arch[1]} hidden neurons"
        )
        plt.ylabel("validation MSE after training")
        plt.xlabel("number of hidden neurons")
        plt.legend()
        plt.savefig("constructed.png")
        plt.close()

    return nn


def prune_nn(
    neuralNet,
    i_train,
    i_validation,
    o_train,
    o_validation,
    margin_error=0.2,
    bool_flag=False,
    verbose=0,
    plot=False,
):
    """
    Run the NN-LFIT pruning step

    :param neuralNet: NN to improve
    :param i_train: train inputs
    :param i_validation: validation inputs
    :param o_train: train outputs
    :param o_validation: validation outputs
    :param margin_error: flexibility over the validation error to prune the NN
    :param boolFlag: boolean variables flag
    :param verbose: degree of verbose
    :param plot: plot flag
    :type neuralNet: NeuralNet
    :type {i_train,o_train,i_validation,o_validation}: ndarray
    :type neuralNet: NeuralNet (or anything if first_step = 'initialized')
    :type margin_error: float
    :type boolFlag: bool
    :type verbose: int
    :type plot: bool
    :shape {i_train,o_train,i_validation,o_validation}: (transitions number, variables number)

    :return nn: pruned NN
    :return prun_data_mask_in: input mask after pruning
    :rtype bb: NeuralNet
    :rtype prun_data_mask_in: ndarray
    """

    n_invar = i_train.shape[1]

    i_train_validation = np.copy(np.concatenate((i_train, i_validation), axis=0))
    o_train_validation = np.copy(np.concatenate((o_train, o_validation), axis=0))

    nn = deepcopy(neuralNet)
    if verbose > 0:
        logger.info("Pruning NN...")
    start_params = nn.n_params

    ref_params = nn.n_params + 1

    param_list = [nn.n_params]

    prun_data_mask_in = np.array(range(n_invar))

    while nn.n_params < ref_params:
        if nn.arch[0] == 0 or nn.arch[1] == 0:
            break

        ref_params = nn.n_params
        for layer_idx in range(2):
            error = compute_mse(
                nn,
                i_train_validation,
                o_train_validation,
                discFlag=False,
                bool_flag=bool_flag,
            )

            if verbose > 0:
                logger.info("Validation MSE at the start: %s", error)

            perc = 0.5

            ref_error = np.copy(error)
            max_error = np.copy((1 + margin_error) * ref_error)

            best_error = np.copy(ref_error)
            best_W = deepcopy(nn.W)
            best_B = deepcopy(nn.B)
            best_P = deepcopy(nn.P)
            best_n_params = np.copy(nn.n_params)

            prev_n_params = np.copy(nn.n_params)

            while True:
                if nn.arch[0] == 0 or nn.arch[1] == 0:
                    break

                nn.prune_weights(layer_idx, perc)

                if nn.n_params == prev_n_params or nn.n_params == best_n_params:
                    if verbose > 0:
                        logger.info("Architecture already tested: exiting.")
                    break
                else:
                    prev_n_params = np.copy(nn.n_params)

                    param_list.append(nn.n_params)

                    nn.learn(i_train, i_validation, o_train, o_validation)
                    error = compute_mse(
                        nn,
                        i_train_validation,
                        o_train_validation,
                        discFlag=False,
                        bool_flag=bool_flag,
                    )

                    if verbose > 0:
                        logger.info(
                            "Pruned: %s/%s remaining",
                            nn.n_params,
                            int(start_params),
                        )
                        logger.info("Validation MSE after retraining: %s", error)

                    if error <= max_error:
                        rm_in = nn.remove_useless_neurons()

                        i_train = np.copy(np.delete(i_train, rm_in, axis=1))
                        i_validation = np.copy(np.delete(i_validation, rm_in, axis=1))
                        i_train_validation = np.copy(np.delete(i_train_validation, rm_in, axis=1))
                        prun_data_mask_in = np.copy(np.delete(prun_data_mask_in, rm_in, axis=0))

                        best_error = np.copy(error)
                        best_W = deepcopy(nn.W)
                        best_B = deepcopy(nn.B)
                        best_P = deepcopy(nn.P)
                        best_n_params = np.copy(nn.n_params)
                        # perc=min(perc*inc_rate,1)
                        perc = 0.5

                        if error < ref_error:
                            ref_error = np.copy(error)
                            max_error = np.copy((1 + margin_error) * ref_error)
                        if verbose > 0:
                            logger.info("New architecture!")

                    else:

                        nn.set_weights(deepcopy(best_W), deepcopy(best_B), deepcopy(best_P))
                        perc *= 0.5

            nn.set_weights(deepcopy(best_W), deepcopy(best_B), deepcopy(best_P))

    if plot:
        plt.figure()
        plt.plot(range(len(param_list)), param_list, "x")
        plt.title(
            f"Pruning, final validation MSE: {best_error:0.3f} with {best_n_params}/{int(start_params)} parameters remaining"
        )
        plt.ylabel("number of parameters")
        plt.xlabel("algorithm epoch")
        plt.savefig("pruned.png")
        plt.close()

    return nn, prun_data_mask_in


def discretize_nn(
    neuralNet,
    i_train,
    i_validation,
    o_train,
    o_validation,
    margin_error=0.2,
    bool_flag=False,
    verbose=0,
    plot=False,
):
    """
    Run the NN-LFIT discretization step

    :param neuralNet: NN to improve
    :param i_train: train inputs
    :param i_validation: validation inputs
    :param o_train: train outputs
    :param o_validation: validation outputs
    :param margin_error: flexibility over the validation error to prune the NN
    :param boolFlag: boolean variables flag
    :param verbose: degree of verbose
    :param plot: plot flag
    :type neuralNet: NeuralNet
    :type {i_train,o_train,i_validation,o_validation}: ndarray
    :type neuralNet: NeuralNet (or anything if first_step = 'initialized')
    :type margin_error: float
    :type boolFlag: bool
    :type verbose: int
    :type plot: bool
    :shape {i_train,o_train,i_validation,o_validation}: (transitions number, variables number)

    :return nn: discretized NN
    :rtype bb: NeuralNet
    """

    i_train_validation = np.copy(np.concatenate((i_train, i_validation), axis=0))
    o_train_validation = np.copy(np.concatenate((o_train, o_validation), axis=0))

    nn = deepcopy(neuralNet)
    error = compute_mse(
        nn, i_train_validation, o_train_validation, discFlag=False, bool_flag=bool_flag
    )

    # define errors
    # start_error = np.copy(error)
    ref_error = np.copy(error)
    max_error = np.copy((1 + margin_error) * ref_error)

    layer_idx = 0
    n = 0
    while n < nn.arch[layer_idx + 1]:
        # for n in range(nn.arch[l+1]): #pour chaque neurone du layer

        # recuperation des combinaisons utiles
        pru = np.where(nn.P[layer_idx][n] == 1)[0]  # indices des poids non nuls
        use_comb = np.array(
            list(itertools.product([0, 1], repeat=pru.shape[0]))
        ).T  # extraction des combinaisons utiles
        # calcul des activations correspondantes
        act = nn.act_func(np.dot(nn.W[layer_idx][n, pru], use_comb) + nn.B[layer_idx][n])[0]

        if verbose > 0:
            logger.info("Clustering hidden neuron %s...", n)
            logger.info("Validation MSE reference: %s%%", ref_error)
            logger.debug("Input neurons id: %s", pru)
            logger.debug("All input combinations: %s", use_comb)
            logger.debug("Corresponding activations: %s", act)

        # calcul du nombre de neurone entrant utiles
        # n_neur = use_comb.shape[0]

        # clustering des activations
        X = act.reshape((act.shape[0], 1))

        n_clusters = 0

        error = 1

        while error > max_error:

            n_clusters += 1

            ms = KMeans(n_clusters=n_clusters)

            ms.fit(X)

            # labels = ms.labels_
            cluster_centers = ms.cluster_centers_

            # labels_unique = np.unique(labels)

            nn.set_neuron_cluster([layer_idx + 1, n], ms)

            error = compute_mse(
                nn,
                i_train_validation,
                o_train_validation,
                discFlag=True,
                bool_flag=bool_flag,
            )

            if verbose > 0:
                logger.info("Number of estimated clusters: %s", n_clusters)
                logger.info("Validation MSE: %s", error)

        if n_clusters == 1:
            if verbose > 0:
                logger.info("Neuron %s removed!", n)
            # nn.B[l+1]+=np.dot(nn.W[l+1]*nn.P[l+1],nn.act_func(nn.B[l])[0])
            # print nn.W[l+1][:,n].shape
            # print nn.B[l+1].shape
            # n_epoch = 100000
            # stop_threshold_learn = 1e-8
            # stop_tau_thresh = 50

            nn.B[layer_idx + 1] += (nn.W[layer_idx + 1][:, n] * nn.P[layer_idx + 1][:, n]).reshape(
                nn.B[layer_idx + 1].shape
            ) * cluster_centers[0]
            nn.remove_neurons([[], [n], []])
            nn.reset_clusters()

            nn.learn(i_train, i_validation, o_train, o_validation)

            error = compute_mse(
                nn,
                i_train_validation,
                o_train_validation,
                discFlag=False,
                bool_flag=bool_flag,
            )

            ref_error = np.copy(error)
            max_error = np.copy((1 + margin_error) * ref_error)

            n = 0
        else:

            if error < ref_error:
                ref_error = np.copy(error)
                max_error = np.copy((1 + margin_error) * ref_error)

            n += 1

    return nn
