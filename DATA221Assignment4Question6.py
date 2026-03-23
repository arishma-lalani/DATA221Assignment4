import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# Load data
fashion_mnist_data = tf.keras.datasets.fashion_mnist
(training_images, training_labels), (testing_images, testing_labels) = fashion_mnist_data.load_data()

# Normalize pixel values to the range [0, 1]
training_images_scaled = training_images / 255.0
testing_images_scaled = testing_images / 255.0

# Reshape images to include the channel dimension
# (Batch Size, Height, Width, Channels)
training_images_reshaped = training_images_scaled.reshape((-1, 28, 28, 1))
testing_images_reshaped = testing_images_scaled.reshape((-1, 28, 28, 1))

# Build CNN
cnn_classification_model = models.Sequential([
    # Convolutional layer:
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),

    # MaxPooling layer:
    layers.MaxPooling2D((2, 2)),

    # Flatten:
    layers.Flatten(),

    # Dense output layer:
    # Softmax turns output into probabilities
    layers.Dense(10, activation='softmax')
])

# Train model
cnn_classification_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("Starting training for 15 epochs:")
training_history = cnn_classification_model.fit(training_images_reshaped, training_labels, epochs=15, validation_split=0.1, verbose=1)

# Show test accuracy
test_loss, test_accuracy_score = cnn_classification_model.evaluate(testing_images_reshaped, testing_labels, verbose=0)
print(f"\nFinal CNN Test Accuracy: {test_accuracy_score}")

'''
Why CNNs are preferred over fully connected networks for image data:
CNNs are way more effective and precise for vision tasks because they employ spatial invariance. This means they
search for local patterns that function anywhere in the image.

What the convolution layer is learning in this task:
The convulsion layer is learning to recognize low-level visual elements. Basic edges, vertical lines, and/or textures
are detected by initial filters. The network integrates these edges during training to identify intricate designs.
'''