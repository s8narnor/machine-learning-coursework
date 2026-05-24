# Assignment 6: Neural Networks
# Dataset: Digits dataset
# Name: Sarthak Narnor
# Roll No: 1220

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# SETUP AND DATA PREPROCESSING

print("--- 1. Loading and Preprocessing Data ---")

# Load the dataset
digits = load_digits()
X = digits.data
y = digits.target.reshape(-1, 1) # Reshape for encoders

print(f"Original feature data shape: {X.shape}")
print(f"Original target data shape: {y.shape}")

# (a) Feature Scaling: Normalize all 64 features to [0, 1]
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# (b) Label Encoding: Convert labels (0-9) to one-hot vectors
encoder = OneHotEncoder(sparse_output=False, categories='auto')
y_onehot = encoder.fit_transform(y)

print(f"One-hot target shape: {y_onehot.shape}")
print(f"Example: Label {y[0][0]} becomes {y_onehot[0]}")

# (c) Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_onehot, test_size=0.2, random_state=42
)

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# NEURAL NETWORK IMPLEMENTATION (SIGMOID)

class NeuralNetwork:
    """
    A simple two-layer (one hidden layer) neural network with Sigmoid activation.
    """
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        # Initialize weights and biases
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * 0.01
        self.b2 = np.zeros((1, self.output_size))

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def _sigmoid_derivative(self, z):
        s = self._sigmoid(z)
        return s * (1 - s)

    def _softmax(self, z):
        # Subtract max(z) for numerical stability
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _compute_loss(self, y_true, y_pred):
        """ Categorical Cross-Entropy Loss """
        m = y_true.shape[0]
        # Add 1e-9 to prevent log(0)
        log_likelihood = -np.log(y_pred[range(m), np.argmax(y_true, axis=1)] + 1e-9)
        loss = np.sum(log_likelihood) / m
        return loss

    def _forward_prop(self, X):
        self.Z1 = X.dot(self.W1) + self.b1
        self.A1 = self._sigmoid(self.Z1)
        self.Z2 = self.A1.dot(self.W2) + self.b2
        self.A2 = self._softmax(self.Z2) # y_pred
        return self.A2

    def _backward_prop(self, X, y_true):
        m = X.shape[0] 

        # Output Layer Gradients
        dZ2 = self.A2 - y_true
        self.dW2 = (1 / m) * self.A1.T.dot(dZ2)
        self.db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)

        # Hidden Layer Gradients
        dA1 = dZ2.dot(self.W2.T)
        dZ1 = dA1 * self._sigmoid_derivative(self.Z1)
        self.dW1 = (1 / m) * X.T.dot(dZ1)
        self.db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

    def _update_params(self):
        self.W1 -= self.learning_rate * self.dW1
        self.b1 -= self.learning_rate * self.db1
        self.W2 -= self.learning_rate * self.dW2
        self.b2 -= self.learning_rate * self.db2

    def fit(self, X_train, y_train, epochs, X_val=None, y_val=None):
        self.loss_history = []
        self.val_accuracy_history = []
        
        y_val_labels = np.argmax(y_val, axis=1) if y_val is not None else None

        for epoch in range(epochs):
            y_pred = self._forward_prop(X_train)
            loss = self._compute_loss(y_train, y_pred)
            self.loss_history.append(loss)
            self._backward_prop(X_train, y_train)
            self._update_params()

            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                val_acc = np.mean(val_preds == y_val_labels)
                self.val_accuracy_history.append(val_acc)
            
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.4f}")

    def predict(self, X):
        probabilities = self._forward_prop(X)
        return np.argmax(probabilities, axis=1)

print("\n--- 2. Part (a) NeuralNetwork (Sigmoid) Class Defined ---")

# HYPERPARAMETER TUNING

print("\n--- 3. Part (b) Starting Hyperparameter Tuning ---")

# Define the search space
hidden_sizes = [8, 16, 32, 64]
learning_rates = [0.1, 0.01, 0.001]
epochs_tuning = 100 # Fixed epochs for tuning

# Store results
results = []
y_test_labels = np.argmax(y_test, axis=1) # For calculating accuracy

for hs in hidden_sizes:
    for lr in learning_rates:
        print(f"Training with hidden_size={hs}, learning_rate={lr}")
        
        model = NeuralNetwork(
            input_size=X_train.shape[1],
            hidden_size=hs,
            output_size=y_train.shape[1],
            learning_rate=lr
        )
        model.fit(X_train, y_train, epochs=epochs_tuning) 
        
        y_pred = model.predict(X_test)
        accuracy = np.mean(y_pred == y_test_labels)
        
        print(f"-> Test Accuracy: {accuracy:.4f}\n")
        results.append({
            "hidden_size": hs,
            "learning_rate": lr,
            "test_accuracy": accuracy
        })

# Present results in a table
results_df = pd.DataFrame(results)
results_pivot = results_df.pivot(
    index='hidden_size', columns='learning_rate', values='test_accuracy'
)
print("\n--- Hyperparameter Tuning Results (Test Accuracy) ---")
print(results_pivot.to_markdown(floatfmt=".4f"))

# VISUALIZATION

print("\n--- 4. Part (b) Training Best Model for Visualization ---")

# Select best model configuration (based on typical results)
BEST_HS = 64
BEST_LR = 0.1
LONG_EPOCHS = 1000

print(f"Training best Sigmoid model (hs={BEST_HS}, lr={BEST_LR}) for {LONG_EPOCHS} epochs...")

best_model = NeuralNetwork(
    input_size=X_train.shape[1],
    hidden_size=BEST_HS,
    output_size=y_train.shape[1],
    learning_rate=BEST_LR
)

# Train and capture history
best_model.fit(
    X_train, y_train, 
    epochs=LONG_EPOCHS, 
    X_val=X_test, 
    y_val=y_test
)
print("Sigmoid training complete.")

# Create plots
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(best_model.loss_history)
plt.title("Sigmoid: Training Loss vs. Epochs")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")

plt.subplot(1, 2, 2)
plt.plot(best_model.val_accuracy_history)
plt.title("Sigmoid: Test Accuracy vs. Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.show()

# ReLU IMPLEMENTATION

class NeuralNetworkReLU:
    """
    A two-layer neural network with ReLU activation in the hidden layer.
    """
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        # He-initialization (better for ReLU)
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * np.sqrt(2. / self.input_size)
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * np.sqrt(2. / self.hidden_size)
        self.b2 = np.zeros((1, self.output_size))

    def _relu(self, z):
        return np.maximum(0, z)

    def _relu_derivative(self, z):
        return (z > 0) * 1

    def _softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _compute_loss(self, y_true, y_pred):
        m = y_true.shape[0]
        log_likelihood = -np.log(y_pred[range(m), np.argmax(y_true, axis=1)] + 1e-9)
        loss = np.sum(log_likelihood) / m
        return loss

    def _forward_prop(self, X):
        self.Z1 = X.dot(self.W1) + self.b1
        self.A1 = self._relu(self.Z1) # <-- CHANGED
        self.Z2 = self.A1.dot(self.W2) + self.b2
        self.A2 = self._softmax(self.Z2)
        return self.A2

    def _backward_prop(self, X, y_true):
        m = X.shape[0]
        dZ2 = self.A2 - y_true
        self.dW2 = (1 / m) * self.A1.T.dot(dZ2)
        self.db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)
        dA1 = dZ2.dot(self.W2.T)
        dZ1 = dA1 * self._relu_derivative(self.Z1) # <-- CHANGED
        self.dW1 = (1 / m) * X.T.dot(dZ1)
        self.db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

    def _update_params(self):
        self.W1 -= self.learning_rate * self.dW1
        self.b1 -= self.learning_rate * self.db1
        self.W2 -= self.learning_rate * self.dW2
        self.b2 -= self.learning_rate * self.db2

    # Re-use the same fit and predict logic
    fit = NeuralNetwork.fit
    predict = NeuralNetwork.predict

print("\n--- 5. Bonus NeuralNetwork (ReLU) Class Defined ---")


# -------------------------------------------------------------------
# 6. BONUS CHALLENGE: ReLU vs. SIGMOID COMPARISON
# -------------------------------------------------------------------
print("\n--- 6. Training ReLU Model for Comparison ---")

relu_model = NeuralNetworkReLU(
    input_size=X_train.shape[1],
    hidden_size=BEST_HS, # 64
    output_size=y_train.shape[1],
    learning_rate=BEST_LR # 0.1
)

# Train and capture history
relu_model.fit(
    X_train, y_train, 
    epochs=LONG_EPOCHS, 
    X_val=X_test, 
    y_val=y_test
)
print("ReLU training complete.")

# --- Compare Final Accuracies ---
sigmoid_acc = best_model.val_accuracy_history[-1]
relu_acc = relu_model.val_accuracy_history[-1]

print(f"\n--- Final Model Comparison ---")
print(f"Sigmoid Model Final Accuracy: {sigmoid_acc:.4f}")
print(f"ReLU Model Final Accuracy:    {relu_acc:.4f}")

# Plot comparison
plt.figure(figsize=(10, 6))
plt.plot(best_model.val_accuracy_history, label="Sigmoid Accuracy")
plt.plot(relu_model.val_accuracy_history, label="ReLU Accuracy", linestyle='--')
plt.title("Sigmoid vs. ReLU Test Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

print("\n--- All tasks complete ---")
