import cv2
import mediapipe as mp
import numpy as np



glasses_files = [
    "glasses/frame1.png",
    "glasses/frame2.png",
    "glasses/frame3.png",
    "glasses/frame4.png"
]

current_glass = 0


# Overlay Function

def overlay_png(background, overlay, x, y, w, h):

    overlay = cv2.resize(overlay, (w, h))

    if overlay.shape[2] < 4:
        return background

    b, g, r, a = cv2.split(overlay)

    mask = a / 255.0

    h_bg, w_bg = background.shape[:2]

    if x < 0:
        w += x
        overlay = overlay[:, -x:]
        x = 0

    if y < 0:
        h += y
        overlay = overlay[-y:, :]
        y = 0

    if x + w > w_bg:
        w = w_bg - x

    if y + h > h_bg:
        h = h_bg - y

    overlay = overlay[:h, :w]

    if h <= 0 or w <= 0:
        return background

    b, g, r, a = cv2.split(overlay)

    mask = a / 255.0

    for c in range(3):
        background[y:y+h, x:x+w, c] = (
            background[y:y+h, x:x+w, c] * (1 - mask)
            + overlay[:, :, c] * mask
        )

    return background


# MediaPipe Face Mesh


mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    h, w, _ = frame.shape

    if results.multi_face_landmarks:

        for face in results.multi_face_landmarks:

            # Left eye outer
            left = face.landmark[33]

            # Right eye outer
            right = face.landmark[263]

            x1 = int(left.x * w)
            y1 = int(left.y * h)

            x2 = int(right.x * w)
            y2 = int(right.y * h)

            eye_width = abs(x2 - x1)

            glass_width = int(eye_width * 1.8)
            glass_height = int(glass_width * 0.45)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            x = center_x - glass_width // 2
            y = center_y - glass_height // 2

            glass = cv2.imread(
                glasses_files[current_glass],
                cv2.IMREAD_UNCHANGED
            )

            if glass is not None:
                frame = overlay_png(
                    frame,
                    glass,
                    x,
                    y,
                    glass_width,
                    glass_height
                )

    cv2.putText(
        frame,
        "N = Next Frame",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Virtual Eyeglass Try On", frame)

    key = cv2.waitKey(1)

    if key == ord('n'):
        current_glass = (current_glass + 1) % len(glasses_files)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()