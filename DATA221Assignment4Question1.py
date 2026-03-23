from sklearn.datasets import load_breast_cancer
import numpy as np

breast_cancer_dataset = load_breast_cancer()

# Make the feature matrix and target vector
breast_cancer_feature_matrix = breast_cancer_dataset.data
breast_cancer_target_labels = breast_cancer_dataset.target

# Report the shape of the features and the labels
count_of_medical_samples, count_of_measures_features = breast_cancer_feature_matrix.shape
count_of_diagnostic_labels = breast_cancer_target_labels.shape[0]

print(f"Feature Matrix Dimensions: {count_of_medical_samples} samples x {count_of_measures_features} features.")
print(f"Target Vector Dimensions: {count_of_diagnostic_labels} labels.")

# Report the number of samples belonging to each class
unique_class_indices, counts_per_diagnostic_category = np.unique(breast_cancer_target_labels, return_counts=True)

# Map numerics to human-readable names
class_label_to_frequency_map = dict(zip(breast_cancer_dataset.target_names, counts_per_diagnostic_category))
print(f"Sample distribution by class: {class_label_to_frequency_map}")

'''
Is the dataset balanced or imbalanced?:
This dataset is mildly imbalanced. This is because the majority class, benign, represents roughly 63% of the total samples,
and the minority class, malignant, represents around 37%.

Why is class balance an important consideration for classification models?:
Since class models are designed for accuracy, they may become biased in favoured of the dominant class. For this reason,
class balancing is important. Errors have different "costs" in the medical field. A false positive is way less harmful than a 
false negative. A model can attain 90% accuracy in a highly unbalanced dataset if it continuously predicts the majority class 
but fails to detect minority cases. Whether or not utilizing Recall and F1-Scores in place of accuracy is based on one's understanding
of balance.
'''