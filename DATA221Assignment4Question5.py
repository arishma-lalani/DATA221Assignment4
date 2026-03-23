from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

# Load data from Q1
breast_cancer_data = load_breast_cancer()
medical_features = breast_cancer_data.data
diagnostic_labels = breast_cancer_data.target

# Split data (80/20 with stratification)
(features_train, features_test, labels_train, labels_test) = train_test_split(medical_features, diagnostic_labels, test_size=0.20, stratify=diagnostic_labels, random_state=42)

# Feature Scaling
feature_scaler = StandardScaler()
standardized_features_train = feature_scaler.fit_transform(features_train)
standardized_features_test = feature_scaler.transform(features_test)

# Constrained Decision Tree (Q3)
constrained_tree_model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
constrained_tree_model.fit(features_train, labels_train)

# Neural Network Model (Q4)
neural_network_classifier = MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=42)
neural_network_classifier.fit(standardized_features_train, labels_train)

# Predictions for both models
tree_predictions = constrained_tree_model.predict(features_test)
neural_network_predictions = neural_network_classifier.predict(standardized_features_test)

# Confusion Matrices
tree_confusion_matrix = confusion_matrix(labels_test, tree_predictions)
nn_confusion_matrix = confusion_matrix(labels_test, neural_network_predictions)

print("Confusion Matrix: Constrained Decision Tree")
print(tree_confusion_matrix)

print("\nConfusion Matrix: Neural Network")
print(nn_confusion_matrix)

'''
Which model is preferred?:
The neural network is what I would prefer. It was almost perfect at identifying the 
actual cancer patients, missing only one. A false positive is better than a false negative
in cancer detection.

Model Advantages and Limitations:

Constrained Decision Tree:
1. Advantage: Transparency is an advantage. The precise "worst radius" thresholds that produced
these 114 predictions are visible.
2. Limitations: Rigid logic is a limitation. 4 malignant patients were incorrectly classified because
they were not taken into consideration.

Neural Network:
1. Advantage: High sensitivity is an advantage. 41/42 malignant cases were properly detected.
2. Limitations: Complexity is a limitation. It is difficult to explain why the model identified those
benign patients as cancer patients.
'''