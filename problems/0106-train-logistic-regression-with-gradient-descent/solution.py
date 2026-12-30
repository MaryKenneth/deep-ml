import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    # Your code here
    weight = np.zeros((X.shape[-1],1))
    bias = 0
    losses = []

    for epoch in range(iterations):

        # 1. Forward pass
        forward = X @ weight + bias
        p = np.squeeze(1 / (1 + np.exp(-forward)))

        # Calculate loss
        loss = -np.sum(y * np.log(p) + (1-y) * np.log(1-p))
        losses.append(round(loss,4))

        # Calculate Gradient
        d_w = (X.T @ (p-y)).reshape(-1,1)
        d_b = np.sum(p-y)

        # Update Parameters
        weight = weight - learning_rate * d_w
        bias = bias - learning_rate * d_b

    bias = round(bias, 4)
    coff = [bias]
    for p in weight.tolist():
        for i in p:
            coff.append(round(i,4))
    return (coff,losses)