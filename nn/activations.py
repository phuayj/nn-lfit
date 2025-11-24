import numpy as np


#############################
### Activation functions
#############################
def sigmoid(z):
    """
    Perform the sigmoid transformation to the pre-activation values

    :param z: the pre-activation values
    :param grad_flag: flag for computing the derivatives w.r.t. z
    :type z: ndarray
    :return y: the activation values
    :return yp: the derivatives w.r.t. z
    :rtype y: ndarray
    :rtype yp: ndarray
    """

    y = 1 / (1 + np.exp(-z))
    yp = y * (1 - y)

    return y, yp


def relu(z):
    """
    Perform the rectified linear unit transformation to the pre-activation values

    :param z: the pre-activation values
    :param grad_flag: flag for computing the derivatives w.r.t. z
    :type z: ndarray
    :return y: the activation values
    :return yp: the derivatives w.r.t. z
    :rtype y: ndarray
    :rtype yp: ndarray
    """
    y = np.copy(z)
    yp = np.copy(z)

    neg_ind = z < 0
    pos_ind = np.logical_not(neg_ind)

    y[neg_ind] = 0
    yp[neg_ind] = 0
    yp[pos_ind] = 1

    return y, yp


def softplus(z):
    """
    Perform the softplus transformation to the pre-activation values

    :param z: the pre-activation values
    :param grad_flag: flag for computing the derivatives w.r.t. z
    :type z: ndarray
    :return y: the activation values
    :return yp: the derivatives w.r.t. z
    :rtype y: ndarray
    :rtype yp: ndarray
    """
    z_copy = np.copy(z)

    ext_ind = abs(z) > 100
    int_ind = np.logical_not(ext_ind)

    y_ext, yp_ext = relu(z)
    y_ext[int_ind] = 0
    yp_ext[int_ind] = 0

    z_copy[ext_ind] = 0

    y_int = np.log(1 + np.exp(z_copy))
    yp_int = 1 / (1 + np.exp(-z_copy))
    y_int[ext_ind] = 0
    yp_int[ext_ind] = 0

    y = y_int + y_ext
    yp = yp_int + yp_ext

    return y, yp


def step(z, val=0.5):

    y = np.copy(z)

    neg_ind = z < val
    pos_ind = np.logical_not(neg_ind)

    y[neg_ind] = 0
    y[pos_ind] = 1

    return y


def softmax(z):
    """
    Perform the softmax transformation to the pre-activation values

    :param z: the pre-activation values
    :type z: ndarray
    :return: the activation values
    :rtype: ndarray
    """
    return np.exp(z - np.max(z, 0)) / np.sum(np.exp(z - np.max(z, 0)), 0.0)
