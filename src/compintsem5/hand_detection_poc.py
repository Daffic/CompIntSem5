import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
FRAME_SIZE = (640, 360) # 16 : 9 


def draw_hand(img, landmarks) -> None:
    h, w = img.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for c in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(img, points[c.start], points[c.end], (0, 255, 0), 2)
    for p in points:
        cv2.circle(img, p, 5, (255, 0, 255), cv2.FILLED)


def main() -> None:
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    cap = cv2.VideoCapture(0)
    pTime = 0.0

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start = time.time()
        while True:
            success, img = cap.read()
            if not success:
                break

            # Kamerabild verkleinern um nicht mit voller Auflösung zu rechnen
            img = cv2.resize(img, FRAME_SIZE, interpolation=cv2.INTER_AREA)
            img = cv2.flip(img, 1)
            imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)

            timestamp_ms = int((time.time() - start) * 1000)
            result = landmarker.detect_for_video(mp_img, timestamp_ms)

            for hand in result.hand_landmarks:
                draw_hand(img, hand)

            cTime = time.time()
            fps = 1 / (cTime - pTime) if pTime else 0
            pTime = cTime

            cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3,
                        (255, 0, 255), 3)

            cv2.imshow("Image", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
