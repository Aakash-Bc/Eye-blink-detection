import numpy as np


EYE_INDICES = {
    "LEFT": [362, 385, 387, 263, 373, 380],
    "RIGHT": [33, 160, 158, 133, 153, 144]
}

def calculate_ear(eye_points):
    """Compute Eye Aspect Ratio (EAR)"""
    
    A = np.linalg.norm(eye_points[1] - eye_points[5])
    B = np.linalg.norm(eye_points[2] - eye_points[4])
    

    C = np.linalg.norm(eye_points[0] - eye_points[3])
    
    return (A + B) / (2.0 * C + 1e-6)  

def get_eye_coordinates(face_landmarks, eye_type, frame_width, frame_height):
    """Convert normalized landmarks to pixel coordinates"""
    indices = EYE_INDICES[eye_type]
    return np.array([(
        int(face_landmarks.landmark[i].x * frame_width),
        int(face_landmarks.landmark[i].y * frame_height)
    ) for i in indices])