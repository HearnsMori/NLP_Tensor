"""
Advanced Deep Learning with TensorFlow
--------------------------------------
Features:
 - Custom dataset pipeline
 - Data augmentation
 - Residual blocks (ResNet-like)
 - Advanced training loop with callbacks
 - Learning-rate scheduler
 - Model checkpoints
 - Visualization and prediction utilities
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

print("GPU Available:", tf.test.is_gpu_available())
print("GPUs:", tf.config.list_physical_devices("GPU"))

def load_dataset():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    return x_train, y_train, x_test, y_test


data_augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.15)
], name="data_augmentation")


def residual_block(x, filters):
    shortcut = x

    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Conv2D(filters, 3, padding="same")(x)
    x = tf.keras.layers.BatchNormalization()(x)

    # match shortcut if needed
    if shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv2D(filters, 1, padding="same")(shortcut)

    x = tf.keras.layers.Add()([x, shortcut])
    x = tf.keras.layers.ReLU()(x)
    return x


def build_model():
    inputs = tf.keras.Input(shape=(32, 32, 3))
    x = data_augment(inputs)

    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)

    # Residual blocks
    x = residual_block(x, 32)
    x = residual_block(x, 64)
    x = residual_block(x, 128)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="AdvancedResNet")
    model.summary()
    return model


def train_model(model, x_train, y_train, x_test, y_test):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "best_model.keras",
            save_best_only=True,
            monitor="val_accuracy",
            mode="max"
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=6,
            restore_best_weights=True
        )
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=25,
        batch_size=64,
        callbacks=callbacks
    )

    return history


def plot_training(history):
    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Loss")
    plt.legend()

    plt.show()



def predict(model, x_test, y_test, index=0):
    class_names = ["airplane", "auto", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

    img = x_test[index]
    plt.imshow(img)
    plt.title("Actual: " + class_names[int(y_test[index])])
    plt.show()

    pred = model.predict(img.reshape(1, 32, 32, 3))[0]
    print("Prediction Probabilities:", pred)

    print("Predicted Class:", class_names[np.argmax(pred)])



if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_dataset()

    model = build_model()

    history = train_model(model, x_train, y_train, x_test, y_test)

    plot_training(history)

    predict(model, x_test, y_test, index=10)
