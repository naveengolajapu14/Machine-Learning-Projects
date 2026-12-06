# Project 2: Handwritten Digit Recognition using CNN (MNIST)

# 1. Import libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 2. Load the MNIST dataset
# MNIST contains 28x28 grayscale images of handwritten digits (0-9).
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# 3. Explore the dataset
# Check the shapes of the images and labels in both datasets.
print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)
print("Testing images:", X_test.shape)
print("Testing labels:", y_test.shape)

# Display one sample image and its correct label.
plt.imshow(X_train[0], cmap="gray")  # cmap="gray" displays the image in grayscale.
plt.title(f"Digit: {y_train[0]}")
plt.axis("off")  # Hide the axes for a cleaner image.
plt.show()

# Display five sample images side by side.
plt.figure(figsize=(10, 4))  # Set the figure width and height.
for i in range(5):
    plt.subplot(1, 5, i + 1)  # Arrange the images in 1 row and 5 columns.
    plt.imshow(X_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")
plt.show()

# 4. Check image dimensions and pixel range
# Each image has 28x28 pixels, with grayscale values ranging from 0 to 255.
print(f"Dimension of image: {X_train[0].shape}")
print(f"Maximum pixel value: {X_train.max()}")
print(f"Minimum pixel value: {X_train.min()}")

# 5. Preprocess the images
# Normalize pixel values from 0-255 to 0-1 to make model training easier.
X_train = X_train / 255.0
X_test = X_test / 255.0

print("Minimum pixel value:", X_train.min())
print("Maximum pixel value:", X_train.max())

# Add a channel dimension because Conv2D expects (height, width, channels).
# MNIST images are grayscale, so the channel count is 1.
X_train = X_train.reshape(-1, 28, 28, 1)  # -1 lets NumPy calculate the image count.
X_test = X_test.reshape(-1, 28, 28, 1)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# 6. Build the CNN model
# Conv2D extracts image features, MaxPooling reduces their size, and Dense layers classify digits.
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),  # Input: 28x28 image with 1 grayscale channel.

    tf.keras.layers.Conv2D(
        32,                 # Learn 32 filters to detect different image patterns.
        (3, 3),             # Each filter examines a 3x3 region.
        activation="relu"  # Replace negative values with zero.
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),  # Keep the maximum value in each 2x2 region.

    tf.keras.layers.Conv2D(
        64,                 # Learn 64 filters to detect more complex patterns.
        (3, 3),             # Use a 3x3 filter for feature extraction.
        activation="relu"  # Apply ReLU to introduce non-linearity.
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),  # Reduce feature-map dimensions again.

    tf.keras.layers.Flatten(),  # Convert the 3D feature maps into a 1D vector.

    tf.keras.layers.Dense(
        64,                 # Use 64 neurons to learn combinations of extracted features.
        activation="relu"  # Apply ReLU before the output layer.
    ),

    tf.keras.layers.Dense(
        10,                     # Output one score for each digit (0-9).
        activation="softmax"   # Convert scores into probabilities that sum to 1.
    )
])

# 7. Display the model architecture
model.summary()  # Shows output shapes and parameter counts for every layer.

# 8. Configure the model for training
model.compile(
    optimizer="adam",  # Updates model weights to reduce prediction errors.
    loss="sparse_categorical_crossentropy",  # Compares predictions with integer class labels.
    metrics=["accuracy"]  # Reports the proportion of correctly classified images.
)

# 9. Train the model
history = model.fit(
    X_train,
    y_train,
    epochs=5,             # Complete 5 passes through the training dataset.
    batch_size=64,        # Process 64 images before updating the model weights.
    validation_split=0.1  # Use 10% of training data to check performance after each epoch.
)

# 10. Save the trained model
model.save("handwritten_digit_model.keras")  # Save the model architecture and learned weights.
print("Model saved successfully!")
