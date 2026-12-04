from neuralNetwork import *
import testXOR as tX
import testBinaryClassification as tBC

def plot_training_history(nn):
    """Plot the training cost over time"""

    plt.figure(figsize = (10, 6))
    plt.plot(nn.costs)
    plt.title('Training Cost Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Cost')
    plt.grid(True)
    plt.show()

def plot_decision_boundary(nn, X, Y, title = "Decision Boundary"):
    """Plot the decision boundary learned by the network"""
    plt.figure(figsize = (10, 8))

    # Create a mesh to plot the decision boundary
    h = 0.01
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = Y[:, 0].min() - 1, Y[:, 0].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), 
                         np.arange(y_min, y_max, h))

    # Make predictions on the mesh
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = nn.predict(mesh_points)
    Z = Z.reshape(xx.shape)

    # Plot the contour and training examples
    plt.contourf(xx, yy, Z, levels = 50, alpha = 0.8, cmap = plt.cm.RdYlBu)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap = plt.cm.RdYlBu)
    plt.colorbar(scatter)
    plt.title(title)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.show() 

# Visualize results
plot_training_history(tBC.nn)
plot_decision_boundary(tBC.nn, tBC.X_test, tBC.Y_test, "Neural Network Decision Boundary")

