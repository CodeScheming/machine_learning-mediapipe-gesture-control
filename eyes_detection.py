import cv2
import mediapipe as mp
import numpy as np

# Initialize mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

# Eye landmarks (left and right) from Mediapipe Face Mesh
LEFT_EYE = [33, 160, 158, 133, 153, 144]   # Outer points of left eye
RIGHT_EYE = [362, 385, 387, 263, 373, 380] # Outer points of right eye

def euclidean_dist(pt1, pt2):
    return np.linalg.norm(np.array(pt1) - np.array(pt2))

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    # Get eye landmark points
    p1 = (int(landmarks[eye_indices[0]].x * w), int(landmarks[eye_indices[0]].y * h))
    p2 = (int(landmarks[eye_indices[1]].x * w), int(landmarks[eye_indices[1]].y * h))
    p3 = (int(landmarks[eye_indices[2]].x * w), int(landmarks[eye_indices[2]].y * h))
    p4 = (int(landmarks[eye_indices[3]].x * w), int(landmarks[eye_indices[3]].y * h))
    p5 = (int(landmarks[eye_indices[4]].x * w), int(landmarks[eye_indices[4]].y * h))
    p6 = (int(landmarks[eye_indices[5]].x * w), int(landmarks[eye_indices[5]].y * h))

    # EAR calculation (vertical / horizontal distance)
    vertical1 = euclidean_dist(p2, p6)
    vertical2 = euclidean_dist(p3, p5)
    horizontal = euclidean_dist(p1, p4)

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

# EAR threshold (tune this depending on your face/camera)
EAR_THRESHOLD = 0.22

# OpenCV webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
        avg_ear = (left_ear + right_ear) / 2.0

        if avg_ear < EAR_THRESHOLD:
            # Eyes closed → red screen
            color = (0, 0, 255)
            status = "Drowsy"
        else:
            # Eyes open → green screen
            color = (0, 255, 0)
            status = "Awake"

        # Draw rectangle with status
        cv2.rectangle(frame, (0, 0), (w, h), color, thickness=50)
        cv2.putText(frame, f"{status}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Press ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
