# ==============================================================================
# Assignment 4: Machine Learning
# Deliverables: 
              # Part (a): Implementation of the Random Forest Model
              # Part (b): Evaluation and Analysis of the Random Forest Model

# Name: Sarthak Narnor
# Roll No: 1220

import numpy as np
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =============================================================================
# PREREQUISITE: Decision Tree Classifier Implementation
# =================================G============================================

class Node:
    """A node in the decision tree."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        """Check if the node is a leaf node."""
        return self.value is not None


class DecisionTreeClassifier:
    """
    Decision Tree Classifier from scratch.
    
    Parameters:
    - min_samples_split (int): Minimum samples required to split a node.
    - max_depth (int): Maximum depth of the tree.
    - n_features (int): Number of features to consider at each split 
                         (for Random Forest).
    """
    def __init__(self, min_samples_split=2, max_depth=100, n_features=None):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.root = None
        self.feature_importances_ = None
        self.n_features_total = None

    def fit(self, X, y):
        """Train the decision tree."""
        self.n_features_total = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_total)
        # Determine the number of features to use for splitting
        self.n_feats_subset = self.n_features if self.n_features else self.n_features_total
        self.n_feats_subset = min(self.n_feats_subset, self.n_features_total)
        
        self.root = self._grow_tree(X, y)

    def _grow_tree(self, X, y, depth=0):
        """Recursively grow the decision tree."""
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        # Check stopping criteria
        if (depth >= self.max_depth or
            n_labels == 1 or
            n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        # Select a random subset of features
        feat_idxs = np.random.choice(n_feats, self.n_feats_subset, replace=False)

        # Find the best split
        best_feat, best_thresh, best_gain = self._best_split(X, y, feat_idxs)

        # Update feature importance
        if best_gain > 0:
            self.feature_importances_[best_feat] += best_gain
        else:
            # If no gain, create a leaf node
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        # Create child nodes
        left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)
        
        return Node(best_feat, best_thresh, left, right)

    def _best_split(self, X, y, feat_idxs):
        """Find the best split (feature and threshold) based on info gain."""
        best_gain = -1
        split_idx, split_thresh = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)
            
            for threshold in thresholds:
                gain = self._information_gain(y, X_column, threshold)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = threshold
        
        return split_idx, split_thresh, best_gain

    def _information_gain(self, y, X_column, split_thresh):
        """Calculate information gain using Gini impurity."""
        # Parent Gini
        parent_gini = self._gini(y)

        # Generate split
        left_idxs, right_idxs = self._split(X_column, split_thresh)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0

        # Weighted average of children Gini
        n = len(y)
        n_l, n_r = len(left_idxs), len(right_idxs)
        g_l, g_r = self._gini(y[left_idxs]), self._gini(y[right_idxs])
        
        child_gini = (n_l / n) * g_l + (n_r / n) * g_r

        # Information gain is parent_gini - child_gini
        ig = parent_gini - child_gini
        return ig

    def _gini(self, y):
        """Calculate Gini impurity."""
        if len(y) == 0:
            return 0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities**2)

    def _split(self, X_column, split_thresh):
        """Split data based on a threshold."""
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def _most_common_label(self, y):
        """Return the most common label in a set."""
        if len(y) == 0:
            return None # Should not happen in a split
        counter = Counter(y)
        most_common = counter.most_common(1)[0][0]
        return most_common

    def predict(self, X):
        """Predict labels for new data."""
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        """Recursively traverse the tree to find a prediction."""
        if node.is_leaf_node():
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)

# =============================================================================
# PART (a): Random Forest Classifier Implementation (with OOB Enhancement)
# =============================================================================

class RandomForestClassifier:
    """
    Random Forest Classifier from scratch.
    
    Parameters:
    - n_trees (int): Number of trees in the forest.
    - max_depth (int): Maximum depth of each tree.
    - min_samples_split (int): Minimum samples required to split a node.
    - n_features (int): Number of features to consider at each split.
    """
    def __init__(self, n_trees=100, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []
        self.n_features_total = None
        self.oob_score_ = None  # <-- UNIQUE FEATURE: OOB Score

    def _most_common_label(self, y):
        """Return the most common label (majority vote)."""
        counter = Counter(y)
        most_common = counter.most_common(1)[0][0]
        return most_common

    def fit(self, X, y):
        """Train the Random Forest and calculate OOB score."""
        self.trees = []
        self.n_features_total = X.shape[1]
        n_samples = X.shape[0]
        
        if self.n_features is None:
            self.n_features = int(np.sqrt(self.n_features_total))
        
        # --- OOB ENHANCEMENT ---
        all_oob_preds = [[] for _ in range(n_samples)]
        
        for _ in range(self.n_trees):
            tree = DecisionTreeClassifier(
                min_samples_split=self.min_samples_split,
                max_depth=self.max_depth,
                n_features=self.n_features
            )
            
            in_bag_idxs = np.random.choice(n_samples, n_samples, replace=True)
            oob_idxs = np.setdiff1d(np.arange(n_samples), np.unique(in_bag_idxs))

            X_sample, y_sample = X[in_bag_idxs], y[in_bag_idxs]
            
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
            
            if len(oob_idxs) > 0:
                X_oob = X[oob_idxs]
                y_pred_oob = tree.predict(X_oob)
                
                for i, idx in enumerate(oob_idxs):
                    all_oob_preds[idx].append(y_pred_oob[i])
        
        # --- OOB ENHANCEMENT ---
        oob_final_preds = []
        oob_true_labels = []
        
        for i in range(n_samples):
            if len(all_oob_preds[i]) > 0:
                final_pred = self._most_common_label(all_oob_preds[i])
                oob_final_preds.append(final_pred)
                oob_true_labels.append(y[i])
        
        if len(oob_true_labels) > 0:
            self.oob_score_ = accuracy_score(oob_true_labels, oob_final_preds)
        else:
            self.oob_score_ = 0.0

    def predict(self, X):
        """Predict labels for new data using majority vote."""
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds, 0, 1)
        y_pred = [self._most_common_label(sample_preds) for sample_preds in tree_preds]
        return np.array(y_pred)

    def get_feature_importances(self):
        """Calculate average feature importance from all trees."""
        if not self.trees:
            return np.zeros(self.n_features_total)
            
        all_importances = np.zeros(self.n_features_total)
        for tree in self.trees:
            total_importance = np.sum(tree.feature_importances_)
            if total_importance > 0:
                all_importances += tree.feature_importances_ / total_importance
            
        return all_importances / len(self.trees)

# =============================================================================
# PART (b): Data Loading, Training, and AIS Evaluation
# =============================================================================

# --- 2. Dataset Preparation (Student Performance) ---
# --- 2. Dataset Preparation (Student Performance) ---
url = "https://raw.githubusercontent.com/sarthak-srivastava/Student-Performance-Dataset/master/student-mat.csv"

try:
    # We use a comma separator for this raw CSV file
    data = pd.read_csv(url, sep=',')
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Please check your internet connection or the new URL.")
    exit()

print("Student Performance dataset loaded successfully.")

# Create the binary target variable 'pass' (1) if G3 >= 10, 'fail' (0) otherwise
data['pass'] = data['G3'].apply(lambda x: 1 if x >= 10 else 0)


# --- 🚀 AIS MODIFICATION (THE CRITICAL CHANGE) 🚀 ---
# To build a true "early-warning" AIS, we MUST remove the "leaky" features
# (G1 and G2) that are only known *after* the intervention period.
# We also drop G3, as it was used to create the 'pass' target.
data = data.drop(['G3', 'G1', 'G2'], axis=1)
print("Data Leakage Removed: G1 and G2 dropped to create early-warning model.")


# --- 3. Data Preprocessing (One-Hot Encoding) ---
# Find all columns that are of 'object' (text) type
categorical_cols = data.select_dtypes(include=['object']).columns

# Use pandas.get_dummies to one-hot encode these columns
data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

print(f"Data preprocessed for AIS. New shape: {data.shape}")

# Separate features (X) and target (y)
X = data.drop('pass', axis=1).values
y = data['pass'].values
feature_names = data.drop('pass', axis=1).columns.tolist()

# --- 5. Training the Model (Split) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")

# --- 1. Model Evaluation (Random Forest) ---
print("\nTraining Random Forest (n_trees=100)...")
rf = RandomForestClassifier(n_trees=100, max_depth=10, min_samples_split=2)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

def get_metrics(y_true, y_pred):
    """Helper function to get all required metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }

# --- ✨ THE UNIQUE RESULT ✨ ---
print(f"\n--- Model Validation ---")
print(f"Out-of-Bag (OOB) Score: {rf.oob_score_:.4f} (Accuracy on training data)")

rf_metrics = get_metrics(y_test, y_pred_rf)
print(f"     Test Set Accuracy: {rf_metrics['Accuracy']:.4f}")
print("Random Forest evaluation complete.")


# --- 2. Comparison with a Single Decision Tree ---
print("\nTraining Single Decision Tree (max_depth=100)...")
dt = DecisionTreeClassifier(max_depth=100, min_samples_split=2, n_features=None)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

dt_metrics = get_metrics(y_test, y_pred_dt)
print("Single Decision Tree evaluation complete.")

# Present Comparison Table
metrics_data = {
    'Random Forest (n=100)': rf_metrics,
    'Single Decision Tree (deep)': dt_metrics
}
metrics_df = pd.DataFrame(metrics_data).T
print("\n--- Model Performance Comparison ---")
print(metrics_df.to_markdown(floatfmt=".4f"))

# --- 3. Visualization: Effect of Number of Trees on RECALL ---
print("\nGenerating 'Recall vs. Number of Trees' plot...")
tree_counts = [1, 5, 10, 25, 50, 100]
recalls = []

for n in tree_counts:
    rf_eval = RandomForestClassifier(n_trees=n, max_depth=10, min_samples_split=2)
    rf_eval.fit(X_train, y_train)
    y_pred = rf_eval.predict(X_test)
    # Use recall_score instead of accuracy_score
    rec = recall_score(y_test, y_pred, zero_division=0)
    recalls.append(rec)
    print(f"  Recall with {n} trees: {rec:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(tree_counts, recalls, marker='o', linestyle='-', color='blue')
plt.title('Model Recall vs. Number of Trees (AIS Focus)')
plt.xlabel('Number of Trees (n_trees)')
plt.ylabel('Test Set Recall')
plt.grid(True)
plt.savefig('recall_vs_n_trees.png')
print("Plot saved as 'recall_vs_n_trees.png'")
# plt.show() # Uncomment to display plot

# --- 3. Visualization: Feature Importance ---
print("\nGenerating 'Feature Importance' plot...")
importances = rf.get_feature_importances()
importance_series = pd.Series(importances, index=feature_names)
sorted_importances = importance_series.sort_values(ascending=False)

# Select top 20 features for readability
top_20_importances = sorted_importances.head(20)

plt.figure(figsize=(12, 10))
sns.barplot(x=top_20_importances.values, 
            y=top_20_importances.index, 
            hue=top_20_importances.index,  
            palette='viridis', 
            legend=False)                 
plt.title('Top 20 Feature Importances (Gini Impurity Reduction)')
plt.xlabel('Average Importance')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Plot saved as 'feature_importance.png'")
plt.show() 
