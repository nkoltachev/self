import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_circles
from sklearn.model_selection import train_test_split
import seaborn as sns

# set seed
np.random.seed(42)
plt.style.use('seaborn-v0_8')

class NeuralNetwork:
    def __init__(self, layers, learning_rate = 0.01):
        """
        Initialize the neural network

        Args:
            layers: List of ints representing the number of neurons in each layer
            learning_rate: Learning rate for gradient descent
        """
        self.layers = layers
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        self.costs = [] # to track training progress

        # Init weights and biases using Xavier installation
        for i in range(len(self.layers)-1):
            # Xavier initialization for better convergence
            w = np.random.randn(self.layers[i], self.layers[i+1]) * np.sqrt(2.0 / self.layers[i])
            b = np.zeros((1, layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)

    def sigmoid(self, z):
        """Sigmoid activation function"""
        # Clip z to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def sigmoid_derivative(self, z):
        """Derivative of sigmoid function"""
        s = self.sigmoid(z)
        return s * (1-s)

    def relu_derivative(self, z):
        """Derivative of ReLU function"""
        return (z > 0).astype(float)

    def tanh(self, z):
        """Tanh activation function"""
        return np.tanh(z)

    def tanh_derivative(self, z):
        """Derivative of tanh function"""
        return 1 - np.tanh(z)**2

    def forward(self, X):
        """
        Forward propagation through network

        Args: 
            X: Input data of shape (m, n_features)

        Returns:
            Output of network
        """

        self.z_values = [] # Store z values for backprop
        self.activations = [X] # Store activation for backprop

        current_input = X

        for i in range(len(self.weights)):
            # Linear transformation: z = Wx + b
            z = np.dot(current_input, self.weights[i]) + self.biases[i]
            self.z_values.append(z)

            # Apply activation function
            if i < len(self.weights) - 1: # Hidden layers use sigmoid
                a = self.sigmoid(z)
            else: # Output layer (no activation) for regression, sigmoid for binary classification
                a = self.sigmoid(z) 

            self.activations.append(a)
            current_input = a 

        return self.activations[-1]

    def backward(self, X, Y, output):
        """
        Backward propagation to compute radients

        Args:
            X: Input data
            Y: True labels
            output: Network output from forward pass
        """
        m = X.shape[0] # Number of training examples

        # Init gradients
        dW = [np.zeros_like(w) for w in self.weights]
        db = [np.zeros_like(b) for b in self.biases]

        # Start with output layer error 
        # For binary classification with sigmoid output
        dz = output - Y 

        #Backpropagate through each layer
        for i in reversed(range(len(self.weights))):
            # Compute gradients for weights and biases
            dW[i] = (1/m) * np.dot(self.activations[i].T, dz)
            db[i] = (1/m) * np.sum(dz, axis = 0, keepdims = True)

            # Compute error for previous layer (if not input layer)
            if i > 0:
                dz = np.dot(dz, self.weights[i].T) * self.sigmoid_derivative(self.z_values[i-1])

            return dW, db

    def update_parameters(self, dW, db):
        """
        Update weights and biases using computed gradients

        Args:
            dW: Gradients for weights
            db: Gradients for biases
        """
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * dW[i]
            self.biases[i] -= self.learning_rate * db[i]

    def compute_cost(self, y_true, y_pred):
        """
        Compute binary cross-entropy loss

        Args:
            y_true: True labels
            y_pred: Predicted probabilities

        Returns: 
            Average loss
        """
        m = y_true.shape[0]
        # Prevent log(0) by adding small epsilon
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        cost = -(1/m) * np.sum(y_true * np.log(y_pred) + (1-y_true) * np.log(1-y_pred))
        return cost 

    def train(self, X, y, epochs = 1000, print_cost = True):
        """
        Train the neural network

        Args:
            X: Training data
            y: Training labels
            epochs: Number of training iterations
            print_cost: Whether to print cost during training
        """
        for epoch in range(epochs):
            # Forward prop
            output = self.forward(X)

            # Compute cost
            cost = self.compute_cost(y, output)
            self.costs.append(cost)

            # Backward prop
            dW, db = self.backward(X, y, output)

            # Update parameters
            self.update_parameters(dW, db)

            # Print progress
            if print_cost and epoch % 100 == 0:
                print(f"Cost after epoch {epoch}: {cost:.6f}")

    def predict(self, X):
        """
        Make predictions on new data

        Args:
            X: Input data
        
        Returns:
            Predictions (probabilities for binary classification)
        """
        return self.forward(X)

    def predict_classes(self, X, threshold = 0.5):
        """
        Make class predictions

        Args:
            X: Input data
            threshold: Decision threshold

        Returns:
            Predicted classes (0 or 1)
        """
        probabilities = self.predict(X)
        return (probabilities > threshold).astype(int)