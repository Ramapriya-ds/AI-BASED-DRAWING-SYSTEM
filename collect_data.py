import cv2
import mediapipe as mp
import numpy as np
import os
import time

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not opening")
    exit()

# Dataset folder path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

labels = {
    ord("1"): "fist",
    ord("2"): "draw",
    ord("3"): "erase",
    ord("4"): "save"
}

current_label = None
count = 0

print("1 - FIST | 2 - DRAW | 3 - ERASE | 4 - SAVE")
print("Press same key again to stop collecting.")
print("Press Q to quit.")

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        for hand in result.multi_hand_landmarks:

            lm = hand.landmark

            data = []

            wrist_x = lm[0].x
            wrist_y = lm[0].y
            wrist_z = lm[0].z

            for point in lm:
                data.extend([
                    point.x - wrist_x,
                    point.y - wrist_y,
                    point.z - wrist_z
                ])

            data = np.array(data, dtype=np.float32)

            scale = np.max(np.abs(data))

            if scale > 0:
                data = data / scale

            mp.solutions.drawing_utils.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

            if current_label is not None:

                folder = os.path.join(DATASET_DIR, current_label)
                os.makedirs(folder, exist_ok=True)

                filename = f"{time.time_ns()}.npy"

                np.save(os.path.join(folder, filename), data)

                count += 1

    cv2.putText(
        frame,
        f"Collecting: {current_label} | Samples: {count}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("Gesture Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key in labels:

        new_label = labels[key]

        if current_label == new_label:
            current_label = None
            print("Stopped:", new_label)
        else:
            current_label = new_label
            print("Collecting:", new_label)

    elif key == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()