"""Train the custom CNN emotion classifier on ``data/train`` / ``data/test``.

The dataset source, licence, and collection/consent details are not yet
documented in this repository (see README and data/README.md) and must be
recorded before the dataset or trained weights are redistributed.

No accuracy or other metric is claimed here: evaluate the trained model on
a held-out set and record the result, split, and date before quoting one.
"""

import logging
import random

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# --- Configuration -----------------------------------------------------------
SEED = 42
TRAIN_DIR = "data/train"
TEST_DIR = "data/test"
IMAGE_SIZE = (48, 48)
BATCH_SIZE = 64
EPOCHS = 60
LEARNING_RATE = 0.0001
NUM_CLASSES = 7
# Modern Keras format; legacy .h5 is also written for test_webcam.py
# compatibility with the previously committed emotion_model.h5.
MODEL_PATH_KERAS = "emotion_model.keras"
MODEL_PATH_H5 = "emotion_model.h5"
CHECKPOINT_PATH = "checkpoints/best_emotion_model.keras"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_model() -> Sequential:
    model = Sequential(
        [
            Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=(48, 48, 1)),
            Conv2D(64, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            Conv2D(128, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(128, kernel_size=(3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            Flatten(),
            Dense(1024, activation="relu"),
            Dropout(0.5),
            Dense(NUM_CLASSES, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    set_seed()

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        shear_range=0.3,
        zoom_range=0.3,
        width_shift_range=0.4,
        height_shift_range=0.4,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    validation_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        color_mode="grayscale",
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    validation_generator = validation_datagen.flow_from_directory(
        TEST_DIR,
        color_mode="grayscale",
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    # Label order comes from folder names; test_webcam.py must match this.
    logger.info("Class indices: %s", train_generator.class_indices)

    model = build_model()
    callbacks = [
        ModelCheckpoint(
            CHECKPOINT_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    logger.info("Starting training for up to %d epochs.", EPOCHS)
    model.fit(
        train_generator,
        steps_per_epoch=max(1, train_generator.samples // BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=validation_generator,
        validation_steps=max(1, validation_generator.samples // BATCH_SIZE),
        callbacks=callbacks,
    )

    model.save(MODEL_PATH_KERAS)
    logger.info("Model saved as %s", MODEL_PATH_KERAS)
    try:
        model.save(MODEL_PATH_H5)
        logger.info("Legacy model also saved as %s", MODEL_PATH_H5)
    except Exception:
        logger.exception(
            "Could not save legacy .h5 model; use %s instead.", MODEL_PATH_KERAS
        )


if __name__ == "__main__":
    main()
