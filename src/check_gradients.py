import numpy as np


###############################################################################
# ACTIVATION FUNCTIONS
###############################################################################
def softmax_calculate(X):
    """
    Compute the row-wise softmax function for matrix X.
    """
    max_per_row = np.max(X, axis=1, keepdims=True)
    shifted = X - max_per_row
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def tanh_calculate(X):
    return np.tanh(X)


def tanh_derive(X):
    return 1 - np.tanh(X) ** 2


def relu_calculate(X):
    return np.maximum(0, X)


def relu_derive(X):
    return (X > 0).astype(int)


###############################################################################
# FORWARD AND BACKWARD HELPERS
###############################################################################

def init_random_params(layer_sizes, seed=42):
    """
    Initialize a list of (weight, bias) pairs for an L-layer network.
    layer_sizes: list of length (L+1).
        e.g., [d_in, hidden1, hidden2, ..., d_out]
    seed: random seed for reproducibility.

    Returns:
        params: list of dictionaries with keys {'W', 'b'}
                for each layer from 0..L-1
    """
    np.random.seed(seed)
    params = []
    for i in range(len(layer_sizes) - 1):
        in_dim = layer_sizes[i]
        out_dim = layer_sizes[i + 1]
        # Xavier-like initialization:
        W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / (in_dim + out_dim))
        b = np.zeros((1, out_dim))
        params.append({'W': W, 'b': b})
    return params


def forward_pass(X, params, activations):
    """
    Perform a forward pass through all L layers + final softmax.

    X: np.ndarray of shape (N, d_in)
    params: list of dictionaries: [{'W':..., 'b':...}, ...] for each layer
    activations: list of callables for each layer (except final softmax).
                 Example: [relu_calculate, relu_calculate]
                 for a 2-layer MLP before final softmax.

    Returns:
      - caches: a list of intermediate results used for backprop
                Each element is a dict with keys:
                   'Z' : pre-activation
                   'A' : post-activation (layer output)
      - output: the final output of the network (softmax probabilities),
                shape (N, d_out)
    """
    caches = []
    A = X  # input to the first layer
    L = len(params)  # number of layers

    for i in range(L - 1):
        W = params[i]['W']
        b = params[i]['b']
        # Linear
        Z = A @ W + b  # shape (N, out_dim)
        # Nonlinear
        A_next = activations[i](Z)
        caches.append({'Z': Z, 'A': A, 'A_next': A_next})
        A = A_next

    # Last layer (L-th) is connected to final softmax
    W_final = params[L - 1]['W']
    b_final = params[L - 1]['b']

    Z_final = A @ W_final + b_final  # shape (N, d_out)
    caches.append({'Z': Z_final, 'A': A})

    # Softmax output
    output = softmax_calculate(Z_final)  # shape (N, d_out)
    return caches, output


def compute_loss_and_acc(y_true, y_pred):
    """
    Compute cross-entropy loss and accuracy.

    y_true: one-hot ground truth of shape (N, d_out)
    y_pred: predicted probabilities (softmax) of shape (N, d_out)

    Returns:
        loss (scalar), accuracy (scalar)
    """
    # Cross-entropy: - sum(y_true * log(y_pred)) / N
    eps = 1e-9
    N = y_true.shape[0]
    log_likelihood = -np.sum(y_true * np.log(y_pred + eps)) / N

    # For accuracy, compare argmax
    correct_preds = np.sum(np.argmax(y_pred, axis=1) == np.argmax(y_true, axis=1))
    accuracy = correct_preds / N
    return log_likelihood, accuracy


def backward_pass(X, y_true, caches, params, activations):
    """
    Compute backward pass for the L-layer network + softmax.

    X:        (N, d_in)
    y_true:   (N, d_out) one-hot
    caches:   list of length L
    params:   list of dict [{'W':..., 'b':...}, ...]
    activations: list of callables (the same used in forward_pass for hidden layers)

    Returns:
      grads: list of dict [{'dW':..., 'db':...}, ...] with same structure as params
    """
    L = len(params)
    grads = [{'dW': None, 'db': None} for _ in range(L)]
    N = X.shape[0]

    # 1) gradient wrt final layer (softmax + cross-entropy)
    #    dZ_final = y_pred - y_true
    Z_final = caches[-1]['Z']  # shape (N, d_out)
    A_prev = caches[-2]['A_next'] if L > 1 else X  # output of last hidden layer or X if there's only 1 layer
    y_pred = softmax_calculate(Z_final)  # shape (N, d_out)

    dZ_final = (y_pred - y_true) / N  # shape (N, d_out)

    # Grad for final W, b
    grads[L - 1]['dW'] = A_prev.T @ dZ_final  # shape (in_dim, out_dim)
    grads[L - 1]['db'] = np.sum(dZ_final, axis=0, keepdims=True)

    # 2) backward for layers L-1 down to 1
    for i in reversed(range(L - 1)):
        # i-th layer
        W_next = params[i + 1]['W']  # layer after i
        Z_i = caches[i]['Z']  # shape (N, out_dim_of_layer_i)
        A_i = caches[i]['A'] if i > 0 else X  # input to layer i or X if i=0

        # The activation function derivative for layer i
        dAct = activations[i]
        if dAct == relu_calculate:
            activation_derivative = relu_derive(Z_i)
        elif dAct == tanh_calculate:
            activation_derivative = tanh_derive(Z_i)
        else:
            raise ValueError("Unknown or missing activation derivative. Provide correct derivative.")

        # backprop from next layer's dZ
        if i == (L - 2):
            # The layer i is right before the final layer
            dZ_next = dZ_final
        else:
            dZ_next = dZ

        # Now compute dZ for this layer:
        # dZ_i = (dZ_next @ W_next.T) * activation_derivative(Z_i)
        dZ = (dZ_next @ W_next.T) * activation_derivative

        # Gradient wrt W_i, b_i
        grads[i]['dW'] = A_i.T @ dZ
        grads[i]['db'] = np.sum(dZ, axis=0, keepdims=True)

    return grads


###############################################################################
# GRADIENT CHECK
###############################################################################
def flatten_params(params):
    """
    Flatten the list of (W, b) dictionaries into a single 1D numpy array.
    Also return an index structure for unflattening later.
    """
    # We'll store all param arrays consecutively in a single vector
    # Keep track of shapes so we can unflatten later
    flat_list = []
    shapes = []
    for layer_dict in params:
        W = layer_dict['W']
        b = layer_dict['b']
        flat_list.append(W.ravel())
        shapes.append(W.shape)
        flat_list.append(b.ravel())
        shapes.append(b.shape)
    flat = np.concatenate(flat_list)
    return flat, shapes


def unflatten_params(flat, shapes):
    """
    Unflatten a 1D array into list of dictionaries [{'W':..., 'b':...}, ...]
    using the shapes from flatten_params.
    """
    params = []
    idx = 0
    for i in range(0, len(shapes), 2):  # W, b pairs
        W_shape = shapes[i]
        b_shape = shapes[i + 1]

        W_size = np.prod(W_shape)
        b_size = np.prod(b_shape)

        W_flat = flat[idx: idx + W_size]
        idx += W_size
        b_flat = flat[idx: idx + b_size]
        idx += b_size

        W = W_flat.reshape(W_shape)
        b = b_flat.reshape(b_shape)
        params.append({'W': W, 'b': b})
    return params


def flatten_grads(grads):
    """
    Flatten the list of gradients (dW, db) to a single 1D array
    in the same shape order as flatten_params.
    """
    flat_list = []
    for layer_dict in grads:
        dW = layer_dict['dW']
        db = layer_dict['db']
        flat_list.append(dW.ravel())
        flat_list.append(db.ravel())
    flat = np.concatenate(flat_list)
    return flat


def compute_loss_and_grad(params, X, y_true, activations):
    """
    Helper that does a full forward/backward pass and returns:
      - loss (scalar)
      - flattened gradient vector
    """
    # forward
    caches, y_pred = forward_pass(X, params, activations)
    loss, _ = compute_loss_and_acc(y_true, y_pred)

    # backward
    grads = backward_pass(X, y_true, caches, params, activations)

    # flatten gradients
    flat_grads = flatten_grads(grads)
    return loss, flat_grads


def gradient_check(layer_sizes, activations, epsilon=1e-5):
    """
    Perform gradient check for an L-layer network:
    1) Randomly initialize parameters
    2) Do forward/backward pass to compute "analytical" gradients
    3) Do finite-difference approximation for each parameter to verify correctness
    4) Print out max relative difference

    layer_sizes: e.g. [d_in, hidden1, ..., d_out]
    activations: e.g. [relu_calculate, relu_calculate] for 2 hidden layers
    epsilon: step size for finite difference
    """
    # Generate some dummy data
    np.random.seed(123)
    N = 5
    d_in = layer_sizes[0]
    d_out = layer_sizes[-1]

    X = np.random.randn(N, d_in)
    # For classification, let's do one-hot vectors for y
    y_int = np.random.randint(0, d_out, size=(N,))
    y_true = np.zeros((N, d_out))
    for i in range(N):
        y_true[i, y_int[i]] = 1

    # 1) Initialize random params
    params = init_random_params(layer_sizes, seed=42)

    # 2) Forward/backward to get analytical gradients
    loss_analytic, grad_analytic = compute_loss_and_grad(params, X, y_true, activations)

    # 3) Finite difference approach
    flat_params, shapes = flatten_params(params)

    grad_numeric = np.zeros_like(flat_params)

    for i in range(len(flat_params)):
        old_val = flat_params[i]

        # +epsilon
        flat_params[i] = old_val + epsilon
        params_plus = unflatten_params(flat_params, shapes)
        loss_plus, _ = compute_loss_and_grad(params_plus, X, y_true, activations)

        # -epsilon
        flat_params[i] = old_val - epsilon
        params_minus = unflatten_params(flat_params, shapes)
        loss_minus, _ = compute_loss_and_grad(params_minus, X, y_true, activations)

        # finite difference
        grad_numeric[i] = (loss_plus - loss_minus) / (2.0 * epsilon)

        # restore
        flat_params[i] = old_val

    # Compare
    # For numerical stability, we use "relative difference"
    #   diff = ||grad_analytic - grad_numeric|| / (||grad_analytic|| + ||grad_numeric|| + eps)
    eps_stability = 1e-9
    diff_norm = np.linalg.norm(grad_analytic - grad_numeric)
    denom = np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric) + eps_stability
    rel_diff = diff_norm / denom

    print("======================================")
    print("Gradient Check Results:")
    print(f"Analytical Grad (first 10 elems): {grad_analytic[:10]}")
    print(f"Numeric Grad (first 10 elems):    {grad_numeric[:10]}")
    print(f"||grad_analytic - grad_numeric|| = {diff_norm:.8f}")
    print(f"Relative difference = {rel_diff:.8e}")
    print("======================================")


###############################################################################
# MAIN SCRIPT
###############################################################################
if __name__ == "__main__":
    # Example: a 3-layer network with dimensions [2 -> 4 -> 3]
    # i.e. input dimension = 2, one hidden layer = 4, output dimension = 3
    # Then we have L=2 layers in total.
    layer_sizes = [2, 4, 3]

    # For each hidden layer we define an activation.
    # If we have L=2 layers, the first layer is hidden => let's say ReLU,
    # the second layer is connected to the final softmax => we do not apply
    # an activation function to the final layer’s logits (we do softmax externally).
    # So `activations` should have exactly L-1 = 1 activation for the hidden layer.
    # If you had L=3 layers, you'd have 2 hidden layers => 2 activation functions in the list, etc.
    activations = [relu_calculate]  # just 1 hidden layer activation

    # Run gradient check
    gradient_check(layer_sizes, activations, epsilon=1e-5)
