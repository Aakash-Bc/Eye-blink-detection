import cv2
import numpy as np
import os
import mediapipe as mp
from utils.helpers import calculate_ear, get_eye_coordinates, EYE_INDICES


EAR_THRESHOLD = 0.21
CONSECUTIVE_FRAMES = 3
TEXT_COLOR = (36, 255, 12)

def detect_blinks(video_path, output_path):
    
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return 0
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    blink_counter = 0
    total_blinks = 0
    frame_counter = 0
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        frame_counter += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            
            left_eye = get_eye_coordinates(face_landmarks, "LEFT", width, height)
            right_eye = get_eye_coordinates(face_landmarks, "RIGHT", width, height)
            
            
            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0
            
            
            if avg_ear < EAR_THRESHOLD:
                blink_counter += 1
            else:
                if blink_counter >= CONSECUTIVE_FRAMES:
                    total_blinks += 1
                    cv2.putText(frame, "BLINK!", (width//2-50, 100), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
                blink_counter = 0
            
            
            for point in left_eye:
                cv2.circle(frame, tuple(point), 2, (0, 255, 0), -1)
            for point in right_eye:
                cv2.circle(frame, tuple(point), 2, (0, 255, 0), -1)
            
            
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_COLOR, 2)
            cv2.putText(frame, f"Blinks: {total_blinks}", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_COLOR, 2)
        else:
            cv2.putText(frame, "NO FACE DETECTED", (width//2-150, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        
        
        cv2.putText(frame, f"Frame: {frame_counter}", (20, height-30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        
        
        out.write(frame)
    
    
    cap.release()
    out.release()
    face_mesh.close()
    return total_blinks

if __name__ == "__main__":
    print("=== EYE BLINK DETECTION FROM VIDEOS ===")
    
    
    os.makedirs("input_videos", exist_ok=True)
    os.makedirs("output_videos", exist_ok=True)
    
    
    input_dir = os.path.abspath("input_videos")
    output_dir = os.path.abspath("output_videos")
    
    print(f"Looking for videos in: {input_dir}")
    
    
    files = os.listdir("input_videos")
    print(f"Found {len(files)} file(s) in input_videos:")
    
    for i, filename in enumerate(files, 1):
        print(f"  {i}. {filename}")
    
    
    processed_count = 0
    
    for video_name in os.listdir("input_videos"):
        input_path = os.path.join("input_videos", video_name)
        output_path = os.path.join("output_videos", f"blink_{video_name}")
        
        
        if os.path.isdir(input_path):
            print(f"\nSkipping directory: {video_name}")
            continue
            
        
        if video_name.lower().endswith((".mp4", ".avi", ".mov")):
            print(f"\nProcessing video: {video_name}")
            blink_count = detect_blinks(input_path, output_path)
            print(f"Detected {blink_count} blinks")
            print(f"Saved to: {output_path}")
            processed_count += 1
        else:
            print(f"\nSkipping unsupported file: {video_name}")

    print("\n" + "="*50)
    if processed_count > 0:
        print(f"Successfully processed {processed_count} video(s)")
        print(f"Output folder: {output_dir}")
    else:
        print("No videos processed! Possible reasons:")
        print("   - No video files in input_videos folder")
        print("   - Video files have unsupported format (must be .mp4, .avi, .mov)")
        print("   - Files are actually directories")
        print(f"   - Files are located in: {input_dir}")
    
    print("Processing complete!")