"""Real-time emotion detection via DeepFace (pretrained models).

NOTE: This script does NOT use the locally trained ``emotion_model.h5``.
It uses DeepFace's pretrained emotion model. For inference with the CNN
trained by ``train_model.py``, run ``test_webcam.py`` instead.

Gender inference is disabled by default (see ENABLE_GENDER_INFERENCE):
inferring gender from a face is error-prone and can misgender people, so
this project does not display it unless explicitly opted in.
"""

import logging

import cv2
from deepface import DeepFace

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CAMERA_INDEX = 0
FRAME_SCALE = 0.5  # Shrink frames before analysis for speed.
DETECTOR_BACKEND = "opencv"
# Opt-in only. Keep False unless you have a considered, consented use case.
ENABLE_GENDER_INFERENCE = False


def main() -> None:
    actions = ["emotion"]
    if ENABLE_GENDER_INFERENCE:
        actions.append("gender")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Could not open webcam at index %d.", CAMERA_INDEX)
        return

    logger.info("Starting DeepFace emotion detection. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read a frame from the webcam; stopping.")
                break

            small_frame = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
            try:
                results = DeepFace.analyze(
                    small_frame,
                    actions=actions,
                    enforce_detection=False,
                    detector_backend=DETECTOR_BACKEND,
                    silent=True,
                )
                if isinstance(results, dict):
                    results = [results]

                for res in results:
                    region = res["region"]
                    scale = int(1 / FRAME_SCALE)
                    x = region["x"] * scale
                    y = region["y"] * scale
                    w = region["w"] * scale
                    h = region["h"] * scale
                    label = res["dominant_emotion"]
                    if ENABLE_GENDER_INFERENCE:
                        label = f"{res['dominant_gender']}, {label}"

                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
            except Exception:
                # A single bad frame should not crash the stream, but the
                # failure must be visible instead of silently swallowed.
                logger.exception("DeepFace analysis failed for this frame.")

            cv2.imshow("Emotion Detector (DeepFace)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
