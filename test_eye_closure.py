"""
Test Eye Closure Detection - 3.5 Second Alert System
This script helps you test t        print("🔍 High Sensitivity Eye Closure & Yawning Test Started")
        print("📏 Eye Threshold: EAR < 0.28 for 1.2 seconds = ALARM")
        print("👄 Yawn Threshold: MAR > 0.65 for 0.5 seconds = ALARM")
        print("👁️ Close your eyes or yawn to test the detection")
        print("⚡ HIGH SENSITIVITY MODE - Very responsive!")
        print("🎯 Press 'Q' to quit")e closure timing without running the full system
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
from scipy.spatial import distance as dist

# Same config as main.py - HIGH SENSITIVITY
EYE_AR_THRESH = 0.28       # Increased sensitivity threshold
EYE_AR_CONSEC_FRAMES = 36  # 1.2 seconds at 30fps (more sensitive)
MOUTH_AR_THRESH = 0.65     # Mouth aspect ratio for yawning
MOUTH_AR_CONSEC = 15       # Consecutive frames for yawning

class EyeClosureTest:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        # Use same eye landmarks as main.py - 16 points each for better accuracy
        self.LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        self.eye_closed_counter = 0
        self.mouth_open_counter = 0
        self.start_time = time.time()
        
    def calculate_ear(self, landmarks, eye_points, frame_w, frame_h):
        """Calculate Eye Aspect Ratio - Same method as main.py"""
        try:
            # Convert normalized coordinates to pixel coordinates
            eye_landmarks = []
            for point in eye_points:
                x = int(landmarks[point].x * frame_w)
                y = int(landmarks[point].y * frame_h)
                eye_landmarks.append([x, y])
            
            eye_landmarks = np.array(eye_landmarks)
            
            # Calculate vertical distances (same as main.py)
            A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
            B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
            
            # Calculate horizontal distance
            C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
            
            # Calculate EAR
            if C > 0:
                ear = (A + B) / (2.0 * C)
                return ear
            return 0.0
        except:
            return 0.0
    
    def calculate_mar(self, landmarks, mouth_points, frame_w, frame_h):
        """Calculate Mouth Aspect Ratio - Same method as main.py"""
        try:
            mouth_landmarks = []
            for point in mouth_points[:4]:  # Use first 4 points
                x = int(landmarks[point].x * frame_w)
                y = int(landmarks[point].y * frame_h)
                mouth_landmarks.append([x, y])
            
            mouth_landmarks = np.array(mouth_landmarks)
            
            # Calculate vertical distance (mouth opening)
            A = dist.euclidean(mouth_landmarks[0], mouth_landmarks[1])
            
            # Calculate horizontal distance (mouth width)
            B = dist.euclidean(mouth_landmarks[2], mouth_landmarks[3])
            
            if B > 0:
                mar = A / B
                return mar
            return 0.0
        except:
            return 0.0
    
    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Cannot access camera")
            return
        
        print("🔍 Eye Closure & Yawning Test Started")
        print("📏 Eye Threshold: EAR < 0.23 for 3.5 seconds = ALARM")
        print("� Yawn Threshold: MAR > 0.65 for 0.5 seconds = ALARM")
        print("�👁️ Close your eyes or yawn to test the detection")
        print("🎯 Press 'Q' to quit")
        
        with self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.3,  # Increased sensitivity
            min_tracking_confidence=0.3    # Increased sensitivity
        ) as face_mesh:
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                frame_h, frame_w = frame.shape[:2]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                face_results = face_mesh.process(rgb_frame)
                
                if face_results.multi_face_landmarks:
                    face_landmarks = face_results.multi_face_landmarks[0]
                    
                    # Calculate EAR
                    left_ear = self.calculate_ear(face_landmarks.landmark, self.LEFT_EYE, frame_w, frame_h)
                    right_ear = self.calculate_ear(face_landmarks.landmark, self.RIGHT_EYE, frame_w, frame_h)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    # Calculate MAR (Mouth Aspect Ratio)
                    mar = self.calculate_mar(face_landmarks.landmark, self.MOUTH, frame_w, frame_h)
                    
                    # Eye closure logic
                    if avg_ear < EYE_AR_THRESH:
                        self.eye_closed_counter += 1
                    else:
                        if self.eye_closed_counter > 0:
                            self.eye_closed_counter -= 2
                        if self.eye_closed_counter < 0:
                            self.eye_closed_counter = 0
                    
                    # Yawning detection logic
                    if mar > MOUTH_AR_THRESH:
                        self.mouth_open_counter += 1
                    else:
                        if self.mouth_open_counter > 0:
                            self.mouth_open_counter -= 1  # Gradual decrease
                    
                    # Display information
                    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(frame, f"MAR: {mar:.3f}", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(frame, f"Eye Threshold: {EYE_AR_THRESH}", (10, 90), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(frame, f"Mouth Threshold: {MOUTH_AR_THRESH}", (10, 110), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Eye status
                    eye_status = "CLOSED" if avg_ear < EYE_AR_THRESH else "OPEN"
                    eye_color = (0, 0, 255) if avg_ear < EYE_AR_THRESH else (0, 255, 0)
                    cv2.putText(frame, f"Eyes: {eye_status}", (10, 140), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, eye_color, 2)
                    
                    # Mouth status
                    mouth_status = "YAWNING" if mar > MOUTH_AR_THRESH else "NORMAL"
                    mouth_color = (0, 165, 255) if mar > MOUTH_AR_THRESH else (0, 255, 0)
                    cv2.putText(frame, f"Mouth: {mouth_status}", (10, 170), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, mouth_color, 2)
                    
                    # Closure counter and timing
                    current_seconds = self.eye_closed_counter / 30.0
                    cv2.putText(frame, f"Closed time: {current_seconds:.1f}s", (10, 200), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    
                    # Yawning counter and timing
                    yawn_seconds = self.mouth_open_counter / 30.0
                    cv2.putText(frame, f"Yawn time: {yawn_seconds:.1f}s", (10, 230), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
                    
                    # Progress bar for 1.2 seconds
                    progress = min(self.eye_closed_counter / EYE_AR_CONSEC_FRAMES, 1.0)
                    bar_width = 300
                    bar_height = 20
                    bar_x = 10
                    bar_y = 260
                    
                    # Background bar
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
                    
                    # Progress bar
                    progress_width = int(bar_width * progress)
                    if progress < 0.5:
                        bar_color = (0, 255, 255)  # Yellow
                    elif progress < 0.8:
                        bar_color = (0, 165, 255)  # Orange
                    else:
                        bar_color = (0, 0, 255)    # Red
                    
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + progress_width, bar_y + bar_height), bar_color, -1)
                    
                    # Progress text
                    cv2.putText(frame, f"Progress to alarm: {progress*100:.1f}%", (bar_x, bar_y - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Yawning progress bar
                    yawn_progress = min(self.mouth_open_counter / MOUTH_AR_CONSEC, 1.0)
                    yawn_bar_y = bar_y + 30
                    
                    # Yawn background bar
                    cv2.rectangle(frame, (bar_x, yawn_bar_y), (bar_x + bar_width, yawn_bar_y + bar_height), (100, 100, 100), -1)
                    
                    # Yawn progress bar
                    yawn_progress_width = int(bar_width * yawn_progress)
                    if yawn_progress < 0.5:
                        yawn_bar_color = (0, 255, 255)  # Yellow
                    elif yawn_progress < 0.8:
                        yawn_bar_color = (0, 165, 255)  # Orange
                    else:
                        yawn_bar_color = (0, 0, 255)    # Red
                    
                    cv2.rectangle(frame, (bar_x, yawn_bar_y), (bar_x + yawn_progress_width, yawn_bar_y + bar_height), yawn_bar_color, -1)
                    
                    # Yawn progress text
                    cv2.putText(frame, f"Yawn progress: {yawn_progress*100:.1f}%", (bar_x, yawn_bar_y - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Countdown
                    if self.eye_closed_counter > 0:
                        remaining_frames = EYE_AR_CONSEC_FRAMES - self.eye_closed_counter
                        remaining_seconds = remaining_frames / 30.0
                        if remaining_seconds > 0:
                            cv2.putText(frame, f"Time to alarm: {remaining_seconds:.1f}s", (10, 340), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    
                    # ALARM triggers
                    if self.eye_closed_counter >= EYE_AR_CONSEC_FRAMES:
                        cv2.putText(frame, "🚨 DROWSINESS ALARM! 🚨", (50, 380), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                        cv2.putText(frame, f"Eyes closed for {current_seconds:.1f} seconds!", (50, 420), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                        print(f"⚠️ DROWSINESS ALARM! Eyes closed for {current_seconds:.1f} seconds")
                    
                    elif self.mouth_open_counter >= MOUTH_AR_CONSEC:
                        cv2.putText(frame, "😴 YAWNING DETECTED! 😴", (50, 380), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3)
                        cv2.putText(frame, f"Driver appears tired!", (50, 420), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
                        print(f"😴 YAWNING ALARM! Driver appears tired")
                    
                    # Early warnings
                    elif self.eye_closed_counter > 60:  # 2 seconds
                        cv2.putText(frame, "⚠️ Getting drowsy...", (50, 380), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 165, 0), 2)
                    elif self.mouth_open_counter > 8:  # About 0.27 seconds
                        cv2.putText(frame, "⚠️ Yawning detected...", (50, 380), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 165, 0), 2)
                    
                    # Draw simple eye markers
                    for point in self.LEFT_EYE:
                        x = int(face_landmarks.landmark[point].x * frame_w)
                        y = int(face_landmarks.landmark[point].y * frame_h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                    
                    for point in self.RIGHT_EYE:
                        x = int(face_landmarks.landmark[point].x * frame_w)
                        y = int(face_landmarks.landmark[point].y * frame_h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                    
                    # Draw simple mouth markers
                    for point in self.MOUTH[:4]:  # Only first 4 points for clarity
                        x = int(face_landmarks.landmark[point].x * frame_w)
                        y = int(face_landmarks.landmark[point].y * frame_h)
                        cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)
                
                else:
                    cv2.putText(frame, "❌ NO FACE DETECTED", (50, 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                    self.eye_closed_counter = 0
                    self.mouth_open_counter = 0
                
                # Instructions
                cv2.putText(frame, "Close eyes 1.2s OR yawn 0.5s to test alarms (HIGH SENSITIVITY)", (10, frame_h - 40), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(frame, "Press 'Q' to quit", (10, frame_h - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow("Driver Safety Test - HIGH SENSITIVITY MODE", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    test = EyeClosureTest()
    test.run()

if __name__ == "__main__":
    main()
