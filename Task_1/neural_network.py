import numpy as np
import torch
import matplotlib.pyplot as plt
def relu(x):
    return np.maximum(0, x)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )
print("ReLU:", relu(np.array([-2, 0, 3])))
print("Sigmoid:", sigmoid(np.array([0, 1, 2])))
print("Softmax:", softmax(np.array([2.0, 1.0, 0.1])))
print("MSE:", mse(np.array([1, 0]), np.array([0.8, 0.2])))
print("Cross Entropy:", cross_entropy(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
x = 2
t = 10
loss = (w * x + b - t) ** 2
loss.backward()
print("w.grad:", w.grad.item())
print("b.grad:", b.grad.item())
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y = np.array([[0], [1], [1], [0]])
np.random.seed(42)
W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))
learning_rate = 0.5
epochs = 5000
loss_history = []
for epoch in range(epochs):
    hidden = relu(np.dot(X, W1) + b1)
    output = sigmoid(np.dot(hidden, W2) + b2)
    loss = -np.mean(
        y * np.log(output + 1e-8) +
        (1 - y) * np.log(1 - output + 1e-8)
    )
    loss_history.append(loss)
    d_output = (output - y) / len(X)
    dW2 = np.dot(hidden.T, d_output)
    db2 = np.sum(d_output, axis=0, keepdims=True)
    d_hidden = np.dot(d_output, W2.T)
    d_hidden[hidden <= 0] = 0
    dW1 = np.dot(X.T, d_hidden)
    db1 = np.sum(d_hidden, axis=0, keepdims=True)
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
hidden = relu(np.dot(X, W1) + b1)
predictions = sigmoid(np.dot(hidden, W2) + b2)
print("XOR Predictions:", predictions.flatten().round(2))
print("Final Loss:", loss)
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("XOR Neural Network Training Loss")
plt.savefig("loss_curve.png")
plt.show()
print("\n REGULARIZATION ")
print("Dropout: Randomly disables some neurons during training to prevent overfitting.")
print("BatchNorm: Normalizes layer inputs to make training more stable and faster.")
print("Early Stopping: Stops training when validation performance stops improving.")
