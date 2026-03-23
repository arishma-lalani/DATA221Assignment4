from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd

# Load data from Q1
breast_cancer_data = load_breast_cancer()
breast_cancer_feature_matrix = breast_cancer_data.data
breast_cancer_target_labels = breast_cancer_data.target
feature_names_list = breast_cancer_data.feature_names

# Split the data (80/20 with stratification)
(features_train_split, features_test_split, labels_train_split, labels_test_split) = train_test_split(breast_cancer_feature_matrix, breast_cancer_target_labels, test_size=0.20, stratify=breast_cancer_target_labels, random_state=42)

# Initialize/train Constrained Decision Tree
# Set max_depth=3 as a constraint so that overfitting is avoided
constrained_decision_tree_model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)

constrained_decision_tree_model.fit(features_train_split, labels_train_split)

# 2. Calculate accuracy
predictions_constrained_train = constrained_decision_tree_model.predict(features_train_split)
predictions_constrained_test = constrained_decision_tree_model.predict(features_test_split)

constrained_train_accuracy = accuracy_score(labels_train_split, predictions_constrained_train)
constrained_test_accuracy = accuracy_score(labels_test_split, predictions_constrained_test)

print(f"Constrained Tree Training Accuracy: {constrained_train_accuracy}")
print(f"Constrained Tree Test Accuracy: {constrained_test_accuracy}")

# 3. Display top five most important features according to the model
feature_importance_scores = constrained_decision_tree_model.feature_importances_

# Sort and visualize
important_features_ranking = pd.Series(feature_importance_scores, index=feature_names_list).sort_values(ascending=False)

print("\nTop 5 Most Important Medical Features according to model:")
print(important_features_ranking.head(5))

'''
How controlling model complexity affects overfitting:
We stop the tree from producing excessively detailed rules for each training sample by limiting 'max_depth'. 
The discrepancy between test and training accuracy is reduced by doing this. The model becomes more dependable
since it is focused on generalized patters.

How feature importance contributes to interpretability:
Feature importance determines which measurements have the greatest impact on the diagnosis. This converts the
model from a 'black box' into a tool which is visible that can be cross checked. This helps doctors understand
why a prediction has been made.
'''