from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load data from Q1
breast_cancer_data = load_breast_cancer()
breast_cancer_feature_matrix = breast_cancer_data.data
breast_cancer_target_labels = breast_cancer_data.target

# 80/20 train-test split with stratification
(features_train_split, features_test_split, labels_train_split, labels_test_split) = train_test_split(breast_cancer_feature_matrix, breast_cancer_target_labels, test_size=0.20, stratify=breast_cancer_target_labels, random_state=42)

# Initialize/train Decision Tree Classifier
decision_tree_entropy_model = DecisionTreeClassifier(criterion='entropy', random_state=42)

decision_tree_entropy_model.fit(features_train_split, labels_train_split)

# Calculate accuracy for training and testing sets
predictions_on_training_data = decision_tree_entropy_model.predict(features_train_split)
predictions_on_test_data = decision_tree_entropy_model.predict(features_test_split)

training_accuracy_score = accuracy_score(labels_train_split, predictions_on_training_data)
test_accuracy_score = accuracy_score(labels_test_split, predictions_on_test_data)

# Print accuracy
print(f"Decision Tree Training Accuracy: {training_accuracy_score}")
print(f"Decision Tree Test Accuracy: {test_accuracy_score}")

'''
What does entropy represent in the context of decision trees?:
A mathematical indicator of impurity or uncertainty is called entropy. The element with the 
highest entropy has a perfect 50/50 mix of cancerous and benign samples. The Information Gain 
is the difference between the entropy that is calculated by the decision tree before and after
the split. Reducing the entropy until the leaf nodes are as pure as possible is the ultimate aim.

Do the results suggest overfitting or good generalization?:
Overfitting is strongly suggested by these results. The decision tree grew enough to memorize 
the data instead of learning it. This is indicated by the perfect training accuracy of 1.0.
As we see that the test accuracy is reduced to about 0.9123, the model was unable to generalize 
the 114 unseen occurrences.
'''