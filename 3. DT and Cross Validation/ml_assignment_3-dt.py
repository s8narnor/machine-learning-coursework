"""
Assignment 3.1: Implementing the Decision Tree Algorithm from Scratch
Dataset: Iris Dataset
Name: Sarthak Narnor
Roll No: 1220
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from collections import Counter

# Set a random seed for reproducibility
np.random.seed(42)

# =============================================================================
# Node Class
# =============================================================================
class Node:
    """A Node in the Decision Tree."""
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None


# =============================================================================
# DecisionTreeClassifier Class
# =============================================================================
class DecisionTreeClassifier:
    """Decision Tree Classifier using Gini Impurity and Information Gain."""
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def _calculate_gini(self, y):
        if len(y) == 0:
            return 0.0
        class_counts = Counter(y)
        total_samples = len(y)
        gini = 1.0 - sum((count / total_samples) ** 2 for count in class_counts.values())
        return gini

    def _calculate_information_gain(self, y, y_left, y_right, impurity_func):
        parent_impurity = impurity_func(y)
        total_samples = len(y)
        len_left, len_right = len(y_left), len(y_right)

        if total_samples == 0 or len_left + len_right == 0:
            return 0

        weight_left = len_left / total_samples
        weight_right = len_right / total_samples

        weighted_child_impurity = (weight_left * impurity_func(y_left)) + (weight_right * impurity_func(y_right))
        info_gain = parent_impurity - weighted_child_impurity
        return info_gain

    def _find_best_split(self, X, y):
        best_gain = -1
        best_feature_index = None
        best_threshold = None
        n_features = X.shape[1]

        for feature_index in range(n_features):
            X_feature = X[:, feature_index]
            thresholds = np.unique(X_feature)

            for threshold in thresholds:
                y_left = y[X_feature <= threshold]
                y_right = y[X_feature > threshold]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                gain = self._calculate_information_gain(y, y_left, y_right, self._calculate_gini)
                if gain > best_gain:
                    best_gain = gain
                    best_feature_index = feature_index
                    best_threshold = threshold

        return best_feature_index, best_threshold, best_gain

    def _get_most_common_class(self, y):
        return Counter(y).most_common(1)[0][0]

    def _build_tree(self, X, y, depth=0):
        n_samples, _ = X.shape
        n_labels = len(np.unique(y))

        if (self.max_depth is not None and depth >= self.max_depth) or n_samples < self.min_samples_split or n_labels == 1:
            return Node(value=self._get_most_common_class(y))

        feature_index, threshold, gain = self._find_best_split(X, y)
        if gain <= 0:
            return Node(value=self._get_most_common_class(y))

        left_idx = X[:, feature_index] <= threshold
        right_idx = X[:, feature_index] > threshold
        left_child = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right_child = self._build_tree(X[right_idx], y[right_idx], depth + 1)
        return Node(feature_index, threshold, left_child, right_child)

    def fit(self, X, y):
        self.root = self._build_tree(X, y)
        return self

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def print_tree(self, feature_names=None):
        print("\n--- Decision Tree Structure (Text-based) ---")
        def _print_node(node, depth, side=None):
            indent = "    " * depth
            prefix = ""
            if side == 'left':
                prefix = "|--- [True] "
            elif side == 'right':
                prefix = "|--- [False] "
            if node.is_leaf_node():
                print(f"{indent}{prefix}Predict: Class {node.value} (Depth: {depth})")
            else:
                feature = feature_names[node.feature_index] if feature_names else f"Feature {node.feature_index}"
                print(f"{indent}{prefix}{feature} <= {node.threshold:.2f} (Depth: {depth})")
                _print_node(node.left, depth + 1, side='left')
                _print_node(node.right, depth + 1, side='right')
        if self.root:
            _print_node(self.root, 0)
        else:
            print("Tree is not trained yet.")
        print("-------------------------------------------\n")


# =============================================================================
# Data Loading and Preparation
# =============================================================================
iris = load_iris()
X, y = iris.data, iris.target
feature_names, target_names = iris.feature_names, iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def calculate_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


# =============================================================================
# Part (a): Training
# =============================================================================
print("=========================================================")
print("Part (a): Implementation and Training")
print("=========================================================")

dt_model_part_a = DecisionTreeClassifier(max_depth=3, min_samples_split=2)
dt_model_part_a.fit(X_train, y_train)

y_pred_part_a = dt_model_part_a.predict(X_test)
accuracy_part_a = calculate_accuracy(y_test, y_pred_part_a)

print(f"Training Data Samples: {len(X_train)}")
print(f"Testing Data Samples: {len(X_test)}")
print(f"Test Set Accuracy (max_depth=3): {accuracy_part_a * 100:.2f}%\n")


# =============================================================================
# Part (b).1: Evaluation - Max Depth Analysis
# =============================================================================
print("=========================================================")
print("Part (b).1: Evaluation and Max Depth Analysis")
print("=========================================================")

depths = [1, 2, 3, 5, 10, 15]
results = []

for depth in depths:
    model = DecisionTreeClassifier(max_depth=depth, min_samples_split=2)
    model.fit(X_train, y_train)
    train_acc = calculate_accuracy(y_train, model.predict(X_train))
    test_acc = calculate_accuracy(y_test, model.predict(X_test))
    results.append({
        'Max Depth': depth,
        'Training Accuracy': f"{train_acc * 100:.2f}%",
        'Testing Accuracy': f"{test_acc * 100:.2f}%"
    })

results_df = pd.DataFrame(results)

print("\n--- Accuracy vs. Max Depth Table ---")
print(results_df.to_string(index=False))
print("------------------------------------\n")


# =============================================================================
# Part (b).2(i): Tree Structure
# =============================================================================
dt_model_part_a.print_tree(feature_names=feature_names)


# =============================================================================
# Part (b).2(ii): Decision Boundary Plot
# =============================================================================
print("=========================================================")
print("Part (b).2(ii): Decision Boundary Plot (2D)")
print("=========================================================")

FEATURE_1_IDX, FEATURE_2_IDX = 2, 3
F1_NAME, F2_NAME = feature_names[FEATURE_1_IDX], feature_names[FEATURE_2_IDX]

X_2D = X[:, [FEATURE_1_IDX, FEATURE_2_IDX]]
y_2D = y

dt_2d_model = DecisionTreeClassifier(max_depth=3, min_samples_split=2)
dt_2d_model.fit(X_2D, y_2D)

x_min, x_max = X_2D[:, 0].min() - 0.5, X_2D[:, 0].max() + 0.5
y_min, y_max = X_2D[:, 1].min() - 0.5, X_2D[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = dt_2d_model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(10, 7), dpi=100)
plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
scatter = plt.scatter(X_2D[:, 0], X_2D[:, 1], c=y_2D, edgecolors='k', s=20, cmap=plt.cm.RdYlBu)

legend1 = plt.legend(scatter.legend_elements()[0], target_names, loc="lower right", title="Classes")
plt.gca().add_artist(legend1)

plt.xlabel(F1_NAME)
plt.ylabel(F2_NAME)
plt.title(f'Decision Tree Boundary Plot (Max Depth = 3) on {F1_NAME} vs {F2_NAME}')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

print("\nDecision Boundary Plot generated and displayed.")
print("=========================================================")
