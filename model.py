import numpy as np

class MLP:
    def __init__(self, input_size, hidden_size, output_size, activation='relu'):
        """
        初始化两层 MLP
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.activation = activation

        # 参数初始化
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    # -----------------------
    # forward
    # -----------------------
    def forward(self, X):
        """
        前向传播
        X: (N, D)
        """
        self.X = X

        # hidden layer
        self.Z1 = X @ self.W1 + self.b1

        if self.activation == 'relu':
            self.A1 = np.maximum(0, self.Z1)

        elif self.activation == 'sigmoid':
            self.A1 = 1 / (1 + np.exp(-self.Z1))

        elif self.activation == 'tanh':
            self.A1 = np.tanh(self.Z1)

        else:
            raise ValueError("Unsupported activation function")

        # output layer
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.softmax(self.Z2)

        return self.A2

    # -----------------------
    # softmax
    # -----------------------
    def softmax(self, x):
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    # -----------------------
    # backward (核心：整数标签版)
    # -----------------------
    def backward(self, y, learning_rate):
        """
        y: (N,) integer labels
        """

        m = y.shape[0]

        # softmax + cross entropy gradient（关键）
        dZ2 = self.A2.copy()
        dZ2[np.arange(m), y] -= 1  # 这里我们直接使用整数标签
        dZ2 /= m

        # 更新梯度
        self.dW2 = self.A1.T @ dZ2
        self.db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T

        # activation backward
        if self.activation == 'relu':
            dZ1 = dA1 * (self.Z1 > 0)

        elif self.activation == 'sigmoid':
            sig = 1 / (1 + np.exp(-self.Z1))
            dZ1 = dA1 * sig * (1 - sig)

        elif self.activation == 'tanh':
            dZ1 = dA1 * (1 - np.tanh(self.Z1) ** 2)

        else:
            raise ValueError("Unsupported activation function")

        self.dW1 = self.X.T @ dZ1
        self.db1 = np.sum(dZ1, axis=0, keepdims=True)

        # 更新权重和偏置
        self.W1 -= learning_rate * self.dW1
        self.b1 -= learning_rate * self.db1
        self.W2 -= learning_rate * self.dW2
        self.b2 -= learning_rate * self.db2