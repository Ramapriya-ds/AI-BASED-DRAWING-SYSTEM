import cv2
import mediapipe as mp
import numpy as np
import os
import pickle
import time
import tkinter as tk
from PIL import Image, ImageTk

# =========================
# PATH SETTINGS
# =========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "gesture_model.pkl")
DRAWINGS_DIR = os.path.join(BASE_DIR, "drawings")

os.makedirs(DRAWINGS_DIR, exist_ok=True)

# =========================
# LOAD TRAINED MODEL
# =========================

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

centroids = model["centroids"]
gestures = model["gestures"]

# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    hands.close()
    raise RuntimeError("Camera not opening")

WIDTH = 640
HEIGHT = 480

# =========================
# DRAWING VARIABLES
# =========================

canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

brush_size = 5
eraser_size = 25

color = (0, 0, 255)

backgrounds = [
    (0, 0, 0),
    (255, 255, 255),
    (255, 0, 0),
    (0, 255, 0)
]

bg_index = 0
background_color = backgrounds[bg_index]

colors = [
    (0, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 255, 255),
    (0, 165, 255),
    (203, 192, 255),
    (128, 0, 128),
    (255, 255, 255)
]

undo_stack = []
MAX_UNDO = 20

px, py = 0, 0
stroke_active = False

tool = "GESTURE"

current_gesture = "None"
confidence = 0
previous_gesture = "None"

running = True
message = "Ready"

# =========================
# TKINTER WINDOW
# =========================

root = tk.Tk()

root.title("AI Finger Drawing Board")
root.geometry("1400x780")
root.configure(bg="#171827")

header = tk.Label(
    root,
    text="AI FINGER DRAWING BOARD",
    font=("Arial", 23, "bold"),
    bg="#171827",
    fg="white"
)
header.pack(pady=12)

main = tk.Frame(root, bg="#171827")
main.pack(fill="both", expand=True, padx=12, pady=10)

# =========================
# LEFT TOOL PANEL
# =========================

panel = tk.Frame(
    main,
    bg="#292b40",
    width=190
)

panel.pack(side="left", fill="y", padx=8)
panel.pack_propagate(False)

tk.Label(
    panel,
    text="TOOLS",
    font=("Arial", 16, "bold"),
    bg="#292b40",
    fg="white"
).pack(pady=12)

status_label = tk.Label(
    panel,
    text="Ready",
    bg="#292b40",
    fg="#00ffcc",
    wraplength=170
)
status_label.pack(pady=8)


def set_status(text):
    global message
    message = text
    status_label.config(text=text)


def make_button(parent, text, command):
    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Arial", 10, "bold"),
        bg="#454b70",
        fg="white",
        activebackground="#6572aa",
        activeforeground="white",
        relief="flat",
        width=17,
        pady=6
    )


# =========================
# TOOL SELECTION
# =========================

def set_tool(name):
    global tool, px, py, stroke_active

    tool = name
    px, py = 0, 0
    stroke_active = False

    set_status(name + " MODE SELECTED")


make_button(
    panel,
    "GESTURE MODE",
    lambda: set_tool("GESTURE")
).pack(pady=4)

make_button(
    panel,
    "DRAW",
    lambda: set_tool("DRAW")
).pack(pady=4)

make_button(
    panel,
    "ERASE",
    lambda: set_tool("ERASE")
).pack(pady=4)

# =========================
# UNDO
# =========================

def undo():
    global canvas, px, py, stroke_active

    if undo_stack:
        canvas = undo_stack.pop()
        set_status("UNDO SUCCESSFUL")
    else:
        set_status("NOTHING TO UNDO")

    px, py = 0, 0
    stroke_active = False


# =========================
# CLEAR
# =========================

def clear_board():
    global canvas, px, py, stroke_active

    canvas[:] = 0
    undo_stack.clear()

    px, py = 0, 0
    stroke_active = False

    set_status("BOARD CLEARED")


# =========================
# SAVE PNG
# =========================

def save_drawing():
    filename = (
        "drawing_"
        + time.strftime("%Y%m%d_%H%M%S")
        + "_"
        + str(time.time_ns() % 1000000)
        + ".png"
    )

    path = os.path.join(DRAWINGS_DIR, filename)

    output = np.full_like(canvas, background_color)

    mask = np.any(canvas != 0, axis=2)
    output[mask] = canvas[mask]

    if cv2.imwrite(path, output):
        set_status("DRAWING SAVED!")
        print("Saved:", path)
    else:
        set_status("SAVE FAILED!")


make_button(panel, "UNDO", undo).pack(pady=4)
make_button(panel, "SAVE PNG", save_drawing).pack(pady=4)
make_button(panel, "CLEAR", clear_board).pack(pady=4)

# =========================
# BACKGROUND CHANGE
# =========================

def change_background():
    global bg_index, background_color

    bg_index = (bg_index + 1) % len(backgrounds)
    background_color = backgrounds[bg_index]

    set_status("BACKGROUND CHANGED")


make_button(
    panel,
    "BACKGROUND",
    change_background
).pack(pady=5)

# =========================
# BRUSH SIZE
# =========================

def increase_brush():
    global brush_size

    brush_size = min(brush_size + 2, 30)

    brush_label.config(
        text="Brush Size: " + str(brush_size)
    )


def decrease_brush():
    global brush_size

    brush_size = max(brush_size - 2, 1)

    brush_label.config(
        text="Brush Size: " + str(brush_size)
    )


make_button(
    panel,
    "BRUSH +",
    increase_brush
).pack(pady=3)

make_button(
    panel,
    "BRUSH -",
    decrease_brush
).pack(pady=3)

brush_label = tk.Label(
    panel,
    text="Brush Size: 5",
    bg="#292b40",
    fg="white"
)
brush_label.pack(pady=5)

# =========================
# COLOUR SELECTION
# =========================

tk.Label(
    panel,
    text="COLOUR PALETTE",
    font=("Arial", 12, "bold"),
    bg="#292b40",
    fg="white"
).pack(pady=8)


def select_color(col):
    global color

    color = col
    set_status("COLOUR SELECTED")


for col in colors:
    hex_color = "#{:02x}{:02x}{:02x}".format(
        col[2], col[1], col[0]
    )

    tk.Button(
        panel,
        bg=hex_color,
        activebackground=hex_color,
        width=5,
        height=1,
        relief="flat",
        command=lambda c=col: select_color(c)
    ).pack(pady=2)

# =========================
# CAMERA AND CANVAS PANELS
# =========================

display_panel = tk.Frame(main, bg="#292b40")

display_panel.pack(
    side="right",
    fill="both",
    expand=True,
    padx=8
)

camera_frame = tk.Frame(
    display_panel,
    bg="#292b40"
)
camera_frame.pack(side="left", padx=5, pady=10)

board_frame = tk.Frame(
    display_panel,
    bg="#292b40"
)
board_frame.pack(side="right", padx=5, pady=10)

tk.Label(
    camera_frame,
    text="LIVE CAMERA",
    font=("Arial", 14, "bold"),
    bg="#292b40",
    fg="white"
).pack(pady=8)

tk.Label(
    board_frame,
    text="DRAWING CANVAS",
    font=("Arial", 14, "bold"),
    bg="#292b40",
    fg="white"
).pack(pady=8)

camera_label = tk.Label(
    camera_frame,
    bg="black",
    width=640,
    height=480
)
camera_label.pack()

board_label = tk.Label(
    board_frame,
    bg="black",
    width=640,
    height=480
)
board_label.pack()

info_label = tk.Label(
    root,
    text="Gesture: None | Confidence: 0%",
    font=("Arial", 13, "bold"),
    bg="#171827",
    fg="#00ffcc"
)
info_label.pack(pady=10)

# =========================
# GESTURE CLASSIFICATION
# =========================

def recognize_gesture(lm):

    data = []

    wx = lm[0].x
    wy = lm[0].y
    wz = lm[0].z

    for point in lm:
        data.extend([
            point.x - wx,
            point.y - wy,
            point.z - wz
        ])

    data = np.array(data, dtype=np.float32)

    scale = np.max(np.abs(data))

    if scale > 0:
        data /= scale

    distances = {
        name: np.linalg.norm(data - centroids[name])
        for name in gestures
    }

    ordered = sorted(
        distances.items(),
        key=lambda item: item[1]
    )

    predicted = ordered[0][0]

    if len(ordered) > 1:
        best = ordered[0][1]
        second = ordered[1][1]

        score = max(
            0,
            min(
                100,
                ((second - best) / (second + 1e-8)) * 100
            )
        )
    else:
        score = 0

    return predicted, score


# =========================
# CAMERA UPDATE
# =========================

def update_camera():

    global canvas, px, py
    global stroke_active
    global current_gesture, confidence
    global previous_gesture

    if not running:
        return

    success, frame = cap.read()

    if not success:
        set_status("CAMERA ERROR")
        root.after(100, update_camera)
        return

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = hands.process(rgb)

    current_gesture = "None"
    confidence = 0

    hand_position = None

    if result.multi_hand_landmarks:

        for hand in result.multi_hand_landmarks:

            lm = hand.landmark

            current_gesture, confidence = recognize_gesture(lm)

            x = int(lm[8].x * WIDTH)
            y = int(lm[8].y * HEIGHT)

            hand_position = (x, y)

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    # DETERMINE ACTION

    if tool == "DRAW":
        action = "draw"

    elif tool == "ERASE":
        action = "erase"

    else:
        action = current_gesture

    # DRAWING ACTIONS

    if hand_position is not None:

        x, y = hand_position

        if action == "draw":

            if not stroke_active:
                undo_stack.append(canvas.copy())

                if len(undo_stack) > MAX_UNDO:
                    undo_stack.pop(0)

                stroke_active = True
                px, py = x, y

            else:
                # NEON GLOW
                glow = np.zeros_like(canvas)

                cv2.line(
                    glow,
                    (px, py),
                    (x, y),
                    color,
                    brush_size * 4,
                    cv2.LINE_AA
                )

                glow = cv2.GaussianBlur(
                    glow,
                    (21, 21),
                    0
                )

                canvas = cv2.addWeighted(
                    canvas, 1.0,
                    glow, 0.8,
                    0
                )

                # NEON CENTER
                cv2.line(
                    canvas,
                    (px, py),
                    (x, y),
                    color,
                    brush_size,
                    cv2.LINE_AA
                )

                px, py = x, y

        elif action == "erase":

            if not stroke_active:
                undo_stack.append(canvas.copy())

                if len(undo_stack) > MAX_UNDO:
                    undo_stack.pop(0)

                stroke_active = True

            cv2.circle(
                canvas,
                (x, y),
                eraser_size,
                (0, 0, 0),
                -1
            )

            px, py = x, y

        else:
            px, py = 0, 0
            stroke_active = False

        if tool == "GESTURE" and action == "save":
            if previous_gesture != "save":
                save_drawing()

    else:
        px, py = 0, 0
        stroke_active = False


    previous_gesture = current_gesture

    # CAMERA DISPLAY

    cv2.putText(
        frame,
        "GESTURE: " + current_gesture.upper(),
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "TOOL: " + tool,
        (15, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # DRAWING CANVAS DISPLAY

    board = np.full_like(
        canvas,
        background_color
    )

    mask = np.any(canvas != 0, axis=2)

    board[mask] = canvas[mask]

    # CONVERT TO TKINTER IMAGES

    camera_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    board_rgb = cv2.cvtColor(
        board,
        cv2.COLOR_BGR2RGB
    )

    camera_image = ImageTk.PhotoImage(
        Image.fromarray(camera_rgb)
    )

    board_image = ImageTk.PhotoImage(
        Image.fromarray(board_rgb)
    )

    camera_label.config(image=camera_image)
    camera_label.image = camera_image

    board_label.config(image=board_image)
    board_label.image = board_image

    info_label.config(
        text=(
            f"Gesture: {current_gesture} | "
            f"Confidence: {confidence:.1f}% | "
            f"Brush: {brush_size}"
        )
    )

    root.after(15, update_camera)


# =========================
# CLOSE APPLICATION
# =========================

def close_app():

    global running

    running = False

    cap.release()
    hands.close()

    root.destroy()


root.protocol(
    "WM_DELETE_WINDOW",
    close_app
)

# =========================
# START APPLICATION
# =========================

update_camera()

root.mainloop()