import numpy as np

def softmax_regression_loss(X, Y, W, b):
    """
    Computes the softmax regression loss and its gradients.

    Parameters
    ----------
    X : np.ndarray, shape (num_features, num_samples)
        The input features for all samples.
    Y : np.ndarray, shape (num_classes, num_samples)
        One-hot encoded labels.
    W : np.ndarray, shape (num_features, num_classes)
        Weight matrix.
    b : np.ndarray, shape (num_classes, 1)
        Bias vector.

    Returns
    -------
    loss : float
        The softmax loss value (averaged over num_samples).
    grad_W : np.ndarray, shape (num_features, num_classes)
        The gradient of the loss with respect to W.
    grad_b : np.ndarray, shape (num_classes, 1)
        The gradient of the loss with respect to b
        (with matching shape to b).
    grad_X : np.ndarray, shape (num_features, num_samples)
        The gradient of the loss with respect to X
        (useful if you need to backpropagate through X).
    """
    num_samples = Y.shape[1]

    # 1) Compute logits for each sample (num_samples x num_classes):
    #    - X.T has shape (num_samples, num_features)
    #    - W has shape (num_features, num_classes)
    #    - b is reshaped to (1, num_classes) for broadcasting
    logits = np.dot(X.T, W) + b.reshape(1, -1)

    # 2) Numerical stability adjustment: subtract the max per row (sample)
    max_logits = np.max(logits, axis=1, keepdims=True)
    logits_stable = logits - max_logits

    # 3) Compute softmax probabilities
    exp_logits = np.exp(logits_stable)
    softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # 4) Compute the average negative log-likelihood (cross-entropy) loss
    #    Y has shape (num_classes, num_samples),
    #    softmax_probs has shape (num_samples, num_classes).
    log_softmax_probs = np.log(softmax_probs + 1e-15)  # to avoid log(0)
    loss_unnorm = Y * log_softmax_probs.T  # shape: (num_classes, num_samples)
    loss = -np.sum(loss_unnorm) / num_samples

    # 5) Compute gradients w.r.t. W, b, and X
    #    dsoftmax has shape (num_samples, num_classes)
    dsoftmax = (softmax_probs - Y.T)  # shape: (num_samples, num_classes)

    #   grad_W: X has shape (num_features, num_samples),
    #           dsoftmax has shape (num_samples, num_classes)
    grad_W = np.dot(X, dsoftmax) / num_samples

    #   grad_b: sum across samples => originally (num_classes,),
    #           reshape to (num_classes,1) to match b's shape
    grad_b = np.sum(dsoftmax, axis=0) / num_samples
    grad_b = grad_b.reshape(-1, 1)

    #   grad_X: W is (num_features, num_classes),
    #           (softmax_probs - Y.T).T is (num_classes, num_samples)
    grad_X = np.dot(W, (softmax_probs - Y.T).T) / num_samples

    return loss, grad_W, grad_b, grad_X

def least_squares_loss(A, b, x, _):
    """
    Computes the least squares loss and its gradient with respect to x.

    Parameters
    ----------
    A : np.ndarray, shape (num_samples, 1)
        Input data/features.
    b : np.ndarray, shape (num_samples, 1) or (num_samples,)
        Target values.
    x : float (or np.ndarray of shape (1,))
        The model parameter we want to optimize (scalar).
    _ : not used, for compatibility with the signature
        that includes "b" in some other contexts (e.g., biases in softmax).

    Returns
    -------
    loss : float
        The mean squared error (MSE) over all samples.
    dx : float
        The gradient of the loss with respect to x.
    0 : placeholder for dw and db (not used in this function).
    0 : placeholder for other gradient terms (not used here).
    """
    num_samples = A.shape[0]

    # 1) Predicted values: y_pred = x * A
    y_pred = x * A

    # 2) Compute MSE: (1/num_samples) * sum( (y_pred - b)^2 )
    loss = np.sum(np.square(y_pred - b)) / num_samples

    # 3) Compute gradient wrt x:
    #    d/dx of ( (x * A_i - b_i)^2 ) = 2 * (x*A_i - b_i) * A_i
    #    Summation over i, then divide by num_samples
    dx = 2.0 * np.dot(A.T, (y_pred - b)) / num_samples

    return loss, dx, 0, 0