import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Load the data
fashion_mnist_data = tf.keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist_data.load_data()

# Labels
fashion_category_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Normalize and Reshape
train_images_scaled = train_images / 255.0
test_images_scaled = test_images / 255.0

train_images_input = train_images_scaled.reshape((-1, 28, 28, 1))
test_images_input = test_images_scaled.reshape((-1, 28, 28, 1))

# Define/train model (Q6)
cnn_classification_model = models.Sequential([layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)), layers.MaxPooling2D((2, 2)), layers.Flatten(), layers.Dense(10, activation='softmax')])

cnn_classification_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("Re-training model for error analysis...")
cnn_classification_model.fit(train_images_input, train_labels, epochs=15, verbose=0)

# Make predictions and confusion matrix
model_predictions_raw = cnn_classification_model.predict(test_images_input)
predicted_class_indices = np.argmax(model_predictions_raw, axis=1)

# Compute confusion matrix
cnn_error_analysis_matrix = confusion_matrix(test_labels, predicted_class_indices)

# Visualize confusion matrix
plt.figure(figsize=(10, 8))
plt.imshow(cnn_error_analysis_matrix, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('CNN Confusion Matrix: Fashion MNIST')
plt.colorbar()

# Add labels and ticks
tick_marks_indices = np.arange(len(fashion_category_names))
plt.xticks(tick_marks_indices, fashion_category_names, rotation=45)
plt.yticks(tick_marks_indices, fashion_category_names)

# Annotate each cell with prediction count
color_limit = cnn_error_analysis_matrix.max() / 2.
for row_idx in range(cnn_error_analysis_matrix.shape[0]):
    for col_idx in range(cnn_error_analysis_matrix.shape[1]):
        plt.text(col_idx, row_idx, format(cnn_error_analysis_matrix[row_idx, col_idx], 'd'),
                 ha="center", va="center",
                 color="white" if cnn_error_analysis_matrix[row_idx, col_idx] > color_limit else "black")

plt.ylabel('True Fashion Category')
plt.xlabel('Predicted Fashion Category')
plt.tight_layout()
plt.show()

# --- 4. Identify/visualize misclassified images
misclassification_indices = np.where(predicted_class_indices != test_labels)[0]

print(f"Total misclassified images found: {len(misclassification_indices)}")

plt.figure(figsize=(12, 4))
for display_idx, sample_idx in enumerate(misclassification_indices[:3]):
    plt.subplot(1, 3, display_idx + 1)
    plt.imshow(test_images[sample_idx], cmap='gray')

    true_label_text = fashion_category_names[test_labels[sample_idx]]
    predicted_label_text = fashion_category_names[predicted_class_indices[sample_idx]]

    plt.title(f"True: {true_label_text}\nPred: {predicted_label_text}")
    plt.axis('off')

plt.tight_layout()
plt.show()

'''
One pattern observed in the misclassifications:
CNN frequently mixes up shirts with t-shirts or oullovers. This is because the model has to make assumptions 
because of the poor quality of the photos (28x28).

One realistic method to improve the CNN performance:
It would be beneficial to do random rotations and flips to the image during the training phase. This makes the
filters more resilient to change by forcing the CNN to learn the overall essense of an object rather than where
the pixels are placed.
'''