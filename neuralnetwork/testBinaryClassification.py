from neuralNetwork import *


# Generate synthetic dataset
X, y = make_classification(n_samples= 1000, n_features=2, 
                           n_redundant = 0, n_informative = 2, 
                           random_state = 42, n_clusters_per_class = 1)
y = y.reshape(-1, 1) # Reshape for our network

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

# Create and train the network
nn = NeuralNetwork(layers = [2, 4, 3, 1], learning_rate = 0.1)
nn.train(X_train, y_train, epochs = 2000)

# Make predictions
train_predictions = nn.predict_classes(X_train)
test_predictions = nn.predict_classes(X_test)

# Calculate accuracy
train_accuracy = np.mean(train_predictions == y_train) * 100
test_accuracy = np.mean(test_predictions == y_test) * 100

print(f"Training Accuracy: {train_accuracy:.2f}%")
print(f"Test Accuracy: {test_accuracy:.2f}%")