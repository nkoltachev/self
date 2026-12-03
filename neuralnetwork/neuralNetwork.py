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
            w = np.random.randn(self.layers[i], self.layers[i+1]) * np.sqrt(2.0 / self.layers)


