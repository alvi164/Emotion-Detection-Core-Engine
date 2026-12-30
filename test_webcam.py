"""Real-time inference with the locally trained CNN (``emotion_model.h5``).

Despite the filename, this is the trained-model inference script; it is not
an automated test. For DeepFace pretrained-model inference, run
``final_detection.py`` instead.
"""

import logging

import cv2
import numpy as np
from tensorflow.keras.models import load_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CAMERA_INDEX = 0
MODEL_PATH = "emotion_model.h5"
IMAGE_SIZE = (48, 48)
# Must match the folder-name order used in training
# (train_model.py logs train_generator.class_indices; verify before use).
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def main() -> None:
    try:
        model = load_model(MODEL_PATH)
    except Exception:
        logger.exception(
            "Could not load %s. Train it first with train_model.py.", MODEL_PATH
        )
        return

    face_classifier = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_classifier.empty():
        logger.error("Could not load the OpenCV Haar cascade face detector.")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Could not open webcam at index %d.", CAMERA_INDEX)
        return

    logger.info("Starting webcam. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read a frame from the webcam; stopping.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_classifier.detectMultiScale(gray, 1.3, 5)

            for x, y, w, h in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                roi_gray = gray[y : y + h, x : x + w]
                roi_gray = cv2.resize(roi_gray, IMAGE_SIZE, interpolation=cv2.INTER_AREA)

                if np.sum(roi_gray) != 0:
                    roi = roi_gray.astype("float") / 255.0
                    roi = np.expand_dims(roi, axis=0)
                    roi = np.expand_dims(roi, axis=-1)
                    prediction = model.predict(roi, verbose=0)
                    label = EMOTION_LABELS[int(np.argmax(prediction))]
                    cv2.putText(
                        frame,
                        label,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        frame,
                        "No Face Found",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )

            cv2.imshow("Emotion Detector (Press Q to Exit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
