# train_model.py

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt
import os

# --- 1. Define Constants ---
# You can change these. Smaller sizes (like 150x150) train faster.
IMG_WIDTH = 150
IMG_HEIGHT = 150

# How many images to process at once
BATCH_SIZE = 32 

# How many times to go over the entire dataset
EPOCHS = 50  # Start with 20. If accuracy is low, you can increase this later.

base_dir = 'dataset'
train_dir = os.path.join(base_dir, 'train')
validation_dir = os.path.join(base_dir, 'validation')

# --- 2. Get Image Counts (for calculating steps) ---
# This is important for telling Keras how much data to expect in each epoch.
try:
    num_train_fresh = len(os.listdir(os.path.join(train_dir, 'fresh')))
    num_train_rotten = len(os.listdir(os.path.join(train_dir, 'rotten')))
    num_val_fresh = len(os.listdir(os.path.join(validation_dir, 'fresh')))
    num_val_rotten = len(os.listdir(os.path.join(validation_dir, 'rotten')))
except FileNotFoundError:
    print("Error: Make sure your 'dataset' folder is structured correctly:")
    print("dataset/train/fresh, dataset/train/rotten, etc.")
    exit()

total_train = num_train_fresh + num_train_rotten
total_val = num_val_fresh + num_val_rotten

print(f"Total training images: {total_train}")
print(f"Total validation images: {total_val}")


# --- 3. Data Preprocessing & Augmentation ---

# Create a tool (ImageDataGenerator) to automatically prepare our images.
# 'rescale' converts pixel values from [0, 255] to [0, 1], which models prefer.
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,      # Randomly rotate images
    width_shift_range=0.2,  # Randomly shift images horizontally
    height_shift_range=0.2, # Randomly shift images vertically
    shear_range=0.2,        # 'Shear' or 'slant' images
    zoom_range=0.2,         # Randomly zoom in
    horizontal_flip=True,   # Randomly flip images horizontally
    fill_mode='nearest'     # How to fill in new pixels after a rotation/shift
)

# For the validation data, we ONLY rescale it. 
# We don't augment it because we want to test the model on 'real' data.
validation_datagen = ImageDataGenerator(rescale=1./255)

# --- 4. Load Data from Directories ---

# 'flow_from_directory' automatically finds our images, resizes them,
# and sorts them into batches based on the folder structure.
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_WIDTH, IMG_HEIGHT), # Resize all images to this
    batch_size=BATCH_SIZE,
    class_mode='binary'  # 'binary' because we have only two classes (fresh/rotten)
)

validation_generator = validation_datagen.flow_from_directory(
    validation_dir,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# CRITICAL: Note which class is 0 and which is 1
print("Class Indices (this is important!):", train_generator.class_indices)


# --- 5. Build the CNN Model ---
# We build the model layer by layer.
model = Sequential([
    # Layer 1: Convolution + Pooling
    # 32 filters, 3x3 kernel, 'relu' activation
    # 'input_shape' must match our image size (plus 3 for RGB color)
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
    MaxPooling2D(2, 2),

    # Layer 2: Convolution + Pooling
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Layer 3: Convolution + Pooling
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Flatten the 3D feature maps into a 1D vector
    Flatten(),

    # A fully-connected 'Dense' layer with 512 neurons
    Dense(512, activation='relu'),
    
    # 'Dropout' randomly turns off 50% of neurons during training
    # This prevents the model from "memorizing" the training images (overfitting)
    Dropout(0.5),

    # The Output Layer: 1 neuron with 'sigmoid' activation
    # 'sigmoid' outputs a single value between 0 and 1,
    # perfect for binary (fresh/rotten) classification.
    Dense(1, activation='sigmoid')
])

# --- 6. Compile the Model ---
# Tell the model how to learn
model.compile(
    loss='binary_crossentropy', # The best loss function for binary (0 or 1) problems
    optimizer='adam',           # A popular and effective optimizer
    metrics=['accuracy']        # We want to see the 'accuracy' at each step
)

# Print a summary of our model architecture
model.summary()

# --- 7. Train the Model ---
print("\nStarting model training...")
history = model.fit(
    train_generator,
    steps_per_epoch=total_train // BATCH_SIZE, # Batches to run per epoch
    epochs=EPOCHS,                             # Number of times to repeat
    validation_data=validation_generator,
    validation_steps=total_val // BATCH_SIZE,  # Batches to use for validation
    verbose=1
)
print("Training complete!")

# --- 8. Save the Trained Model ---
# We save it in the modern '.keras' format
model_filename = 'food_freshness_model.keras'
model.save(model_filename)
print(f"\nModel saved successfully as {model_filename}")

# --- 9. Visualize Training Results ---
# Plot accuracy and loss to see how the model performed
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(EPOCHS)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()