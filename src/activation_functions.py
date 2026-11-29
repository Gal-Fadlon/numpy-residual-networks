import numpy as np


def softmax_calculate(X):
    """
    Compute the row-wise softmax function for matrix X.

    Parameters
    ----------
    X : np.ndarray
        Input matrix of shape (n_samples, n_features).

    Returns
    -------
    np.ndarray
        The softmax probabilities of X, with the same shape as X.
    """
    # For numerical stability, subtract the maximum value in each row.
    max_per_row = np.max(X, axis=1, keepdims=True)
    shifted = X - max_per_row

    # Exponentiate the shifted values.
    exp_vals = np.exp(shifted)

    # Normalize by the sum of exponentials for each row.
    softmax_output = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    return softmax_output


def tanh_calculate(X):
    """
    Compute the hyperbolic tangent (tanh) element-wise.

    Parameters
    ----------
    X : np.ndarray

    Returns
    -------
    np.ndarray
        Element-wise tanh of X.
    """
    return np.tanh(X)


def tanh_derive(X):
    """
    Compute the derivative of tanh element-wise.

    Parameters
    ----------
    X : np.ndarray

    Returns
    -------
    np.ndarray
        Element-wise derivative of tanh(X), which is 1 - tanh(X)^2.
    """
    return 1 - np.tanh(X) ** 2


def relu_calculate(X):
    """
    Compute the ReLU (Rectified Linear Unit) function element-wise.

    Parameters
    ----------
    X : np.ndarray

    Returns
    -------
    np.ndarray
        Element-wise ReLU of X (all negative values set to 0).
    """
    return np.maximum(0, X)


def relu_derive(X):
    """
    Compute the derivative of ReLU element-wise.

    Parameters
    ----------
    X : np.ndarray

    Returns
    -------
    np.ndarray
        Element-wise derivative of ReLU(X).
        1 if X > 0, else 0.
    """
    return (X > 0).astype(int)
