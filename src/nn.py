import numpy as np
import activation_functions as af
import loss_functions as lf


def tanh_calculate(X):
    """
    Calculates the element-wise hyperbolic tangent of X.

    Parameters
    ----------
    X : np.ndarray
        Input array of any shape.

    Returns
    -------
    np.ndarray
        The element-wise tanh of X.
    """
    return np.tanh(X)


def tanh_derive(X):
    """
    Calculates the derivative of tanh(X) with respect to X.
    Derivative: 1 - (tanh(X))^2

    Parameters
    ----------
    X : np.ndarray
        The input array (same shape as for tanh_calculate).

    Returns
    -------
    np.ndarray
        The element-wise derivative: 1 - tanh(X)^2.
    """
    return 1 - np.tanh(X) ** 2


def relu_calculate(X):
    """
    Calculates the element-wise ReLU of X.

    Parameters
    ----------
    X : np.ndarray
        Input array.

    Returns
    -------
    np.ndarray
        Each element replaced by max(0, x).
    """
    return np.maximum(0, X)


def relu_derive(X):
    """
    Calculates the element-wise derivative of ReLU.
    Derivative is 1 if X>0, else 0.

    Parameters
    ----------
    X : np.ndarray
        The input array (pre-activation).

    Returns
    -------
    np.ndarray
        An array of 1s where X>0, 0s otherwise.
    """
    return (X > 0).astype(int)


# Dictionary of available activations:
activations = {
    "softmax": {
        "calc": af.softmax_calculate,
        "der": lf.softmax_regression_loss
    },
    "least-squares": {
        "calc": lf.least_squares_loss,
        "der": lf.least_squares_loss
    },
    "tanh": {
        "calc": af.tanh_calculate,
        "der": af.tanh_derive
    },
    "relu": {
        "calc": af.relu_calculate,
        "der": af.relu_derive
    }
}


class Layer:
    """
    Represents a standard fully-connected layer with an activation function.

    Attributes
    ----------
    W : np.ndarray
        Weight matrix of shape (output_dim, input_dim).
    b : np.ndarray
        Bias vector of shape (output_dim, 1).
    v_w : np.ndarray
        Momentum accumulator for weights (if needed).
    v_b : np.ndarray
        Momentum accumulator for biases (if needed).
    activation : dict
        A dictionary with keys "calc" and "der" pointing to forward
        and derivative functions.
    X : np.ndarray or None
        The most recent input data fed into this layer. Shape: (input_dim, batch_size).
    Y : np.ndarray or None
        The most recent output data (post-activation). Shape: (output_dim, batch_size).
    dW : np.ndarray or None
        Gradient of the layer output wrt weights.
    db : float or np.ndarray or None
        Gradient of the layer output wrt biases.
    dX : np.ndarray or None
        Gradient of the layer output wrt input X (for backprop).
    """

    def __init__(self, input_dim, output_dim, activation):
        # Random initialization of weights, biases, with normalized magnitude
        self.W = np.random.rand(output_dim, input_dim)
        self.b = np.random.rand(output_dim, 1)
        self.W /= np.linalg.norm(self.W)
        self.b /= np.linalg.norm(self.b)

        # Momentum accumulators
        self.v_w = 0
        self.v_b = 0

        # Activation function and its derivative
        self.activation = activation

        # Placeholders for forward/backward pass
        self.X = None
        self.Y = None
        self.dW = None
        self.db = None
        self.dX = None

    def forward(self, X):
        """
        Forward pass: Z = W*X + b, then apply activation.

        Parameters
        ----------
        X : np.ndarray, shape (input_dim, batch_size)
            Input data to this layer.

        Returns
        -------
        np.ndarray
            Activated output of shape (output_dim, batch_size).
        """
        self.X = X
        self.linear_calc = np.dot(self.W, self.X) + self.b
        self.Y = self.activation["calc"](self.linear_calc)
        return self.Y

    def forward_predict(self, X):
        """
        Forward pass used at prediction time (no saving of intermediate states).

        Parameters
        ----------
        X : np.ndarray, shape (input_dim, batch_size)

        Returns
        -------
        np.ndarray
            Activated output of shape (output_dim, batch_size).
        """
        return self.activation["calc"](np.dot(self.W, X) + self.b)

    def backward(self, dY):
        """
        Backward pass: compute gradients wrt W, b, and X.

        Parameters
        ----------
        dY : np.ndarray, shape (output_dim, batch_size)
            Gradient of the loss wrt this layer's output Y.

        Returns
        -------
        np.ndarray
            The gradient wrt this layer's input X, to be passed to the previous layer.
        """
        # "db_unsummed" is the derivative wrt b before summation along the batch dimension
        db_unsummed = dY * self.activation["der"](self.linear_calc)

        # Summation across the batch dimension for biases
        self.db = np.sum(db_unsummed, axis=1, keepdims=True)

        # Gradient wrt W
        self.dW = np.dot(db_unsummed, self.X.T)

        # Gradient wrt X (propagates to the previous layer)
        self.dX = np.dot(self.W.T, db_unsummed)
        return self.dX

    def update(self, alpha=0.1, beta=0.9):
        """
        Momentum-based update for the weights and biases.

        Parameters
        ----------
        alpha : float
            Learning rate.
        beta : float
            Momentum factor (default 0.9).
        """
        # Update momentum accumulators
        self.v_w = beta * self.v_w + (1 - beta) * self.dW
        self.v_b = beta * self.v_b + (1 - beta) * self.db

        # Gradient descent step
        self.W -= alpha * self.dW
        self.b -= alpha * self.db


class LossLayer(Layer):
    """
    A special 'layer' that actually represents the final loss computation.
    Usually for softmax classification or similar.

    In this design:
      - W, b are transposed to match the usage in softmax_regression_loss, etc.
      - forward() doesn't apply an activation, it just stores X for the final loss calc.
      - backward(Y) computes the loss and its gradients wrt (W, b, X).
    """

    def __init__(self, input_dim, output_dim, activation=activations["softmax"]):
        super().__init__(input_dim, output_dim, activation)
        # Transpose W, b for consistent usage with the given softmax function
        self.W = self.W.T
        self.loss = None

    def forward_predict(self, X):
        """
        Forward pass for prediction:
        usage in classification, typically a softmax-like function.

        Parameters
        ----------
        X : np.ndarray, shape (input_dim, batch_size)

        Returns
        -------
        np.ndarray, shape (output_dim, batch_size)
            The final output probabilities or predictions.
        """
        return self.activation["calc"](
            np.dot(X.T, self.W) + self.b.reshape(1, -1)
        ).T

    def forward(self, X):
        """
        Forward pass for training just stores X for use in backward pass.

        Parameters
        ----------
        X : np.ndarray, shape (input_dim, batch_size)
        """
        self.X = X

    def backward(self, Y):
        """
        Backward pass: compute the loss and the gradients wrt X, W, b.

        Parameters
        ----------
        Y : np.ndarray, shape (num_classes, batch_size)
            The true labels (often one-hot).

        Returns
        -------
        np.ndarray
            Gradient wrt X (the input to this LossLayer).
        """
        self.loss, self.dW, self.db, self.dX = self.activation["der"](self.X, Y, self.W, self.b)
        return self.dX


class ResidualLayer(Layer):
    """
    A residual layer with a skip-connection:
      Y = X + W2 * Activation(W1*X + b).

    For the backward pass, we propagate the derivative
    through both the skip connection and the main path.

    Attributes
    ----------
    W1, W2 : np.ndarray
        Two weight matrices that form the residual block.
    b : np.ndarray
        Bias vector, shape (num_samples, 1).
    """

    def __init__(self, input_dim, num_samples, activation):
        super().__init__(input_dim, num_samples, activation)

        # Additional weight matrices for the residual block
        self.W1 = np.random.rand(num_samples, input_dim)
        self.W2 = np.random.rand(input_dim, num_samples)
        self.W1 /= np.linalg.norm(self.W1)
        self.W2 /= np.linalg.norm(self.W2)

        # We'll reuse self.b as is from the parent class
        self.v_w1 = 0
        self.v_w2 = 0

        self.dW1 = None
        self.dW2 = None

    def forward(self, X):
        """
        Forward pass:
          1) linear_calc = W1 * X + b
          2) act = activation(linear_calc)
          3) output = W2 * act + X (skip connection)

        Parameters
        ----------
        X : np.ndarray, shape (input_dim, batch_size)

        Returns
        -------
        np.ndarray, shape (input_dim, batch_size)
            The residual output.
        """
        self.X = X
        self.linear_calc = self.W1 @ self.X + self.b  # shape (num_samples, batch_size)
        act = self.activation["calc"](self.linear_calc)
        self.Y = self.W2 @ act + X  # shape (input_dim, batch_size)
        return self.Y

    def forward_predict(self, X):
        """
        Forward pass for inference (no intermediate states stored).

        Parameters
        ----------
        X : np.ndarray, shape (input_dim, batch_size)

        Returns
        -------
        np.ndarray
            The output with skip connection.
        """
        return self.W2 @ self.activation["calc"](self.W1 @ X + self.b) + X

    def backward(self, dY):
        """
        Backward pass to compute gradients wrt W1, W2, b, and X.

        Parameters
        ----------
        dY : np.ndarray, shape (input_dim, batch_size)
            Gradient wrt the output of this residual block.

        Returns
        -------
        np.ndarray
            Gradient wrt the input X.
        """
        # derivative of the activation
        lin_der = self.activation["der"](self.linear_calc)

        # part that flows through W2
        W2T_dY = self.W2.T @ dY  # shape (num_samples, batch_size)

        # 'db_unsummed' is the gradient wrt b, prior to summation across batch
        db_unsummed = lin_der * W2T_dY
        self.db = np.sum(db_unsummed, axis=1, keepdims=True)

        # Grad wrt W1, W2
        self.dW1 = db_unsummed @ self.X.T
        self.dW2 = dY @ self.activation["calc"](self.linear_calc).T

        # Gradient wrt X has two paths:
        #   - one through (W1, W2)
        #   - one through the identity skip connection
        #   identity(...) is basically 'X' unchanged, so the derivative is dY
        self.dX = self.W1.T @ db_unsummed + (np.identity(self.W1.shape[1]) @ dY)
        return self.dX

    def update(self, alpha=0.1, beta=0.9):
        """
        Momentum-based parameter update for the residual block.

        Parameters
        ----------
        alpha : float
            Learning rate.
        beta : float
            Momentum factor.
        """
        # Momentum accumulators
        self.v_w1 = beta * self.v_w1 + (1 - beta) * self.dW1
        self.v_w2 = beta * self.v_w2 + (1 - beta) * self.dW2
        self.v_b = beta * self.v_b + (1 - beta) * self.db

        # Gradient descent updates
        self.W1 -= alpha * self.dW1
        self.W2 -= alpha * self.dW2
        self.b -= alpha * self.db


class NeuralNetwork:
    """
    A container for multiple layers (fully-connected, residual, or loss layers).
    Provides forward pass, prediction, backward pass, and update logic.

    Parameters
    ----------
    layers : list of Layer or LossLayer or ResidualLayer instances
        The layers will be executed in sequence for forward
        and in reverse for backward.
    """

    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        """
        Forward pass through all layers in sequence.

        Parameters
        ----------
        X : np.ndarray
            The input data (features).

        Returns
        -------
        np.ndarray
            The final output after passing through all layers.
        """
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def predict(self, X):
        """
        Predict the class index by taking argmax on the final layer's output.

        Parameters
        ----------
        X : np.ndarray

        Returns
        -------
        np.ndarray, shape (batch_size,)
            The predicted class index for each sample.
        """
        Y_probs = self.predict_probs(X)
        return np.argmax(Y_probs, axis=0)

    def predict_probs(self, X):
        """
        Similar to forward(), but uses forward_predict() in each layer,
        which doesn't store intermediate states.

        Parameters
        ----------
        X : np.ndarray

        Returns
        -------
        np.ndarray
            Probabilities or final layer outputs for the input data.
        """
        for layer in self.layers:
            X = layer.forward_predict(X)
        return X

    def backward(self, dY):
        """
        Backward pass through all layers in reverse order.

        Parameters
        ----------
        dY : np.ndarray
            Typically the gradient wrt the last layer's output
            (for a LossLayer, this is the one-hot or target data).
        """
        for layer in reversed(self.layers):
            dY = layer.backward(dY)

    def update(self, alpha):
        """
        Update each layer's parameters (W, b) using the
        momentum accumulators if present.

        Parameters
        ----------
        alpha : float
            Learning rate.
        """
        for layer in self.layers:
            layer.update(alpha)

    def train(self, X, Y, mb_size=32, alpha=0.1, beta=0.9, num_iterations=100):
        """
        Trains the network with mini-batch gradient descent (with momentum).

        Parameters
        ----------
        X : np.ndarray, shape (input_dim, m)
            Training data.
        Y : np.ndarray, shape (output_dim, m)
            Training labels (e.g., one-hot).
        mb_size : int
            Mini-batch size.
        alpha : float
            Learning rate.
        beta : float
            Momentum factor.
        num_iterations : int
            How many epochs (passes over the dataset).

        Returns
        -------
        list
            List of loss values after each epoch (from the final layer).
        """
        losses = []
        for i in range(num_iterations):
            # Ensure the data is divisible by mb_size
            unshaped_m = X.shape[1]
            num_batches = unshaped_m // mb_size
            m = num_batches * mb_size

            # Slice to make sure there's no leftover incomplete batch
            X = X[:, :m]
            Y = Y[:, :m]

            # Shuffle the data
            indices = np.arange(m)
            np.random.shuffle(indices)
            X = X[:, indices]
            Y = Y[:, indices]

            # Process each mini-batch
            for j in range(num_batches):
                start = j * mb_size
                end = (j + 1) * mb_size
                X_mb = X[:, start:end]
                Y_mb = Y[:, start:end]

                # Forward
                self.forward(X_mb)
                # Backward
                self.backward(Y_mb)
                # Update
                self.update(alpha)

            # The final layer's "loss" attribute is updated each time we do backward
            losses.append(self.layers[-1].loss)
        return losses
