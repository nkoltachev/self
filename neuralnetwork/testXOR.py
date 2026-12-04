from neuralNetwork import *

# XOR dataset

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y_xor = np.array([[0], [1], [1], [0]])

print("Training on XOR problem...")
nn_xor = NeuralNetwork(layers = [2, 4, 1], learning_rate = 1.0)
nn_xor.train(X_xor, Y_xor, epochs = 5000)

# Test Xor

xor_predictions = nn_xor.predict(X_xor)
print("\nXOR Results:")
for i in range(len(X_xor)):
    print(f"Input: {X_xor[i]} -> Output: {xor_predictions[i][0]:.3f} -> Predicted: {int(xor_predictions[i][0] > 0.5)}")


