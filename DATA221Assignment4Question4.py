from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load data from Q1
breast_cancer_data = load_breast_cancer()
medical_feature_matrix = breast_cancer_data.data
diagnostic_target_labels = breast_cancer_data.target

# Split the data (80/20 with stratification)
(training_features_split, testing_features_split, training_labels_split, testing_labels_split) = train_test_split(medical_feature_matrix, diagnostic_target_labels, test_size=0.20, stratify=diagnostic_target_labels, random_state=42)

# Standardize input features
# Mean of 0 and standard deviation of 1
feature_standard_scaler = StandardScaler()
standardized_training_features = feature_standard_scaler.fit_transform(training_features_split)
standardized_testing_features = feature_standard_scaler.transform(testing_features_split)

# Train a Neural Network
# hidden_layer_sizes=(16,) creates one hidden layer with 16 neurons
# activation='logistic' makes a sigmoid-like behaviour for hidden layers
neural_network_binary_classifier = MLPClassifier(hidden_layer_sizes=(16,), activation='relu', solver='adam', max_iter=500, random_state=42)

neural_network_binary_classifier.fit(standardized_training_features, training_labels_split)

# Calculate accuracy
predictions_nn_training = neural_network_binary_classifier.predict(standardized_training_features)
predictions_nn_testing = neural_network_binary_classifier.predict(standardized_testing_features)

nn_training_accuracy = accuracy_score(training_labels_split, predictions_nn_training)
nn_testing_accuracy = accuracy_score(testing_labels_split, predictions_nn_testing)

print(f"Neural Network Training Accuracy: {nn_training_accuracy}")
print(f"Neural Network Test Accuracy: {nn_testing_accuracy}")

'''
Why feature scaling is necessary for neural networks:
Features that have large magnitudes would produce very large gradients without scaling, blocking smaller
but just as significant features. Scaling guarantees that each feature has equal impact on the model.

What an epoch represents during neural network training:
Every sample in the training set has been processed forward and backward through the neural network during
and epoch. The model utilizes numerous epochs to modify internal weights in order to determine the ideal
boundary between different situations.
'''