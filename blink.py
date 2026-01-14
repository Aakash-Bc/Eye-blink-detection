from collections import deque
import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime
import imutils
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import time

# Initialize Mediapipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# Landmark indices for facial features
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_EYEBROW = 159
RIGHT_EYEBROW = 386
NOSE_BRIDGE = 1

# Thresholds
EAR_THRESHOLD = 0.20
CONSECUTIVE_FRAMES = 2
EYEBROW_MOVEMENT_THRESHOLD = 0.03

# Variables
blink_count = 0
blink_consecutive_frames = 0
last_blink_time = None
blink_detected = False
debug_mode = False
prev_eyebrow_height_left = None
prev_eyebrow_height_right = None
ear_avg = 0.0

# Log file
log_file = open("blinks_log.txt", "a")

# Plot setup
MAX_EAR_VALUES = 150
ear_values = deque([0.0] * MAX_EAR_VALUES, maxlen=MAX_EAR_VALUES)
frame_numbers = deque(range(-MAX_EAR_VALUES, 0), maxlen=MAX_EAR_VALUES)
plot_width = 640
plot_height = 240

fig, ax = plt.subplots(figsize=(plot_width / 100, plot_height / 100), dpi=100)
line_ear, = ax.plot([], [], color='lime', linewidth=1, label='Eye Aspect Ratio')
ax.axhline(y=EAR_THRESHOLD, color='blue', linestyle='--', linewidth=1, label='Blink Threshold')
ax.set_title('Real-Time Eye Aspect Ratio (EAR)', fontsize=10, fontweight='bold')
ax.set_xlabel('Frame Number', fontsize=8)
ax.set_ylabel('EAR', fontsize=8)
ax.set_ylim(0, 0.5)
ax.tick_params(axis='both', which='major', labelsize=6)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(fontsize=6, loc='upper right')
fig.tight_layout()
canvas = FigureCanvas(fig)


def calculate_ear(eye_points, landmarks_proto, image_w, image_h):
    coords = [(landmarks_proto[i].x * image_w, landmarks_proto[i].y * image_h)
              for i in eye_points if 0 <= i < len(landmarks_proto)]
    if len(coords) != 6:
        return 0.0
    coords = np.array(coords)
    A = np.linalg.norm(coords[1] - coords[5])
    B = np.linalg.norm(coords[2] - coords[4])
    C = np.linalg.norm(coords[0] - coords[3])
    return (A + B) / (2.0 * C) if C != 0 else 0.0


def calculate_eyebrow_movement(landmarks_proto, image_h):
    if not (0 <= NOSE_BRIDGE < len(landmarks_proto) and
            0 <= LEFT_EYEBROW < len(landmarks_proto) and
            0 <= RIGHT_EYEBROW < len(landmarks_proto)):
        return 0.0, 0.0
    nose_y = landmarks_proto[NOSE_BRIDGE].y * image_h
    eyebrow_left_y = landmarks_proto[LEFT_EYEBROW].y * image_h
    eyebrow_right_y = landmarks_proto[RIGHT_EYEBROW].y * image_h
    height_left = abs(eyebrow_left_y - nose_y) / image_h
    height_right = abs(eyebrow_right_y - nose_y) / image_h
    return height_left, height_right


def draw_visuals(frame, landmarks_proto, ear_left, ear_right, blink_count, blink_detected, debug_mode):
    image_h, image_w = frame.shape[:2]
    if debug_mode:
        for idx in LEFT_EYE + RIGHT_EYE + [LEFT_EYEBROW, RIGHT_EYEBROW, NOSE_BRIDGE]:
            if 0 <= idx < len(landmarks_proto):
                x = int(landmarks_proto[idx].x * image_w)
                y = int(landmarks_proto[idx].y * image_h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
    cv2.putText(frame, f"EAR Left: {ear_left:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"EAR Right: {ear_right:.2f}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"EAR Avg: {ear_avg:.2f}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Blinks: {blink_count}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if blink_detected:
        cv2.putText(frame, "Blink Detected!", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def update_graph(ear_value):
    ear_values.append(ear_value)
    frame_numbers.append(frame_numbers[-1] + 1 if frame_numbers else 0)
    line_ear.set_data(list(frame_numbers), list(ear_values))
    ax.set_xlim(frame_numbers[0], frame_numbers[-1] + 1)
    canvas.draw()
    graph_image = np.array(canvas.buffer_rgba())[:, :, :3]
    return cv2.cvtColor(graph_image, cv2.COLOR_RGB2BGR)


def main():
    global blink_count, blink_consecutive_frames, last_blink_time, blink_detected
    global debug_mode, prev_eyebrow_height_left, prev_eyebrow_height_right, ear_avg

    p_time = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Camera not found.")
            break

        frame = cv2.flip(frame, 1)  # Correct mirror view
        display_frame = frame.copy()
        display_h, display_w = display_frame.shape[:2]
        process_frame = imutils.resize(frame, width=320)
        rgb_process_frame = cv2.cvtColor(process_frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_process_frame)
        ear_avg = 0.0

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            ear_left = calculate_ear(LEFT_EYE, landmarks.landmark, display_w, display_h)
            ear_right = calculate_ear(RIGHT_EYE, landmarks.landmark, display_w, display_h)
            ear_avg = (ear_left + ear_right) / 2.0
            height_left, height_right = calculate_eyebrow_movement(landmarks.landmark, display_h)
            eyebrow_moving = False

            if prev_eyebrow_height_left is not None and prev_eyebrow_height_right is not None:
                delta_left = abs(height_left - prev_eyebrow_height_left)
                delta_right = abs(height_right - prev_eyebrow_height_right)
                if delta_left > EYEBROW_MOVEMENT_THRESHOLD or delta_right > EYEBROW_MOVEMENT_THRESHOLD:
                    eyebrow_moving = True

            prev_eyebrow_height_left = height_left
            prev_eyebrow_height_right = height_right

            if ear_avg < EAR_THRESHOLD and not eyebrow_moving:
                blink_consecutive_frames += 1
            else:
                if blink_consecutive_frames >= CONSECUTIVE_FRAMES:
                    blink_count += 1
                    blink_detected = True
                    last_blink_time = datetime.now()
                    log_file.write(f"Blink #{blink_count} at {last_blink_time.strftime('%H:%M:%S.%f')[:-3]}\n")
                    log_file.flush()
                blink_consecutive_frames = 0

            if blink_detected and (datetime.now() - last_blink_time).total_seconds() > 0.5:
                blink_detected = False

            draw_visuals(display_frame, landmarks.landmark, ear_left, ear_right, blink_count, blink_detected, debug_mode)
        else:
            cv2.putText(display_frame, "No Face Detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            prev_eyebrow_height_left = None
            prev_eyebrow_height_right = None

        graph_image = update_graph(ear_avg)
        combined_frame = np.vstack((display_frame, graph_image))

        c_time = time.time()
        fps = 1 / (c_time - p_time) if (c_time - p_time) != 0 else 0
        p_time = c_time
        cv2.putText(combined_frame, f"FPS: {int(fps)}", (plot_width - 100, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Blink Detection", combined_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            debug_mode = not debug_mode

    cap.release()
    cv2.destroyAllWindows()
    log_file.close()
    face_mesh.close()
    plt.close(fig)


if __name__ == "__main__":
    main()
