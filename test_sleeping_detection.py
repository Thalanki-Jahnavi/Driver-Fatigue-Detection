#!/usr/bin/env python3
"""
Enhanced Sleeping Detection Test Script
Tests the multi-level drowsiness detection system for better sleeping detection.
"""

import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import time

class SleepingDetectionTest:
    def __init__(self):
        # Multi-level drowsiness detection thresholds (same as main.py)
        self.EYE_AR_SEVERE_THRESH = 0.35    # Very closed eyes (sleeping)
        self.EYE_AR_MODERATE_THRESH = 0.28  # Moderate drowsiness
        self.EYE_AR_LIGHT_THRESH = 0.23     # Light drowsiness
        
        # Frame thresholds for each level
        self.SEVERE_FRAMES = 10    # ~0.33 seconds
        self.MODERATE_FRAMES = 20  # ~0.67 seconds
        self.LIGHT_FRAMES = 30     # ~1.0 seconds
        
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Eye landmarks for EAR calculation
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        # Initialize counters
        self.eye_closed_counter = 0
        self.ear_history = deque(maxlen=10)
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("🧪 Enhanced Sleeping Detection Test")
        print("=" * 50)
        print("Multi-Level Thresholds:")
        print(f"  🔴 SEVERE: EAR < {self.EYE_AR_SEVERE_THRESH} ({self.SEVERE_FRAMES} frames)")
        print(f"  🟠 MODERATE: EAR < {self.EYE_AR_MODERATE_THRESH} ({self.MODERATE_FRAMES} frames)")
        print(f"  🟡 LIGHT: EAR < {self.EYE_AR_LIGHT_THRESH} ({self.LIGHT_FRAMES} frames)")
        print("=" * 50)
        print("Instructions:")
        print("- Close your eyes gradually to test different levels")
        print("- Simulate sleeping by keeping eyes closed")
        print("- Press 'q' to quit, 'r' to reset counters")
        print("=" * 50)
    
    def calculate_ear(self, landmarks, eye_indices):
        """Calculate Eye Aspect Ratio for given eye landmarks."""
        try:
            # Get the eye landmarks
            eye_points = []
            for idx in eye_indices:
                x = landmarks[idx].x
                y = landmarks[idx].y
                eye_points.append([x, y])
            
            eye_points = np.array(eye_points, dtype=np.float32)
            
            # Calculate the euclidean distances between the two sets of
            # vertical eye landmarks (x, y)-coordinates
            A = np.linalg.norm(eye_points[1] - eye_points[5])
            B = np.linalg.norm(eye_points[2] - eye_points[4])
            
            # Calculate the euclidean distance between the horizontal
            # eye landmark (x, y)-coordinates
            C = np.linalg.norm(eye_points[0] - eye_points[3])
            
            # Calculate the eye aspect ratio
            ear = (A + B) / (2.0 * C)
            return ear
            
        except Exception as e:
            return 0.25  # Default value if calculation fails
    
    def run_test(self):
        """Run the sleeping detection test."""
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame_count += 1
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with MediaPipe
            results = self.face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    landmarks = face_landmarks.landmark
                    
                    # Calculate EAR for both eyes
                    left_ear = self.calculate_ear(landmarks, self.LEFT_EYE)
                    right_ear = self.calculate_ear(landmarks, self.RIGHT_EYE)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    # Add to history
                    self.ear_history.append(avg_ear)
                    smooth_ear = np.mean(self.ear_history)
                    
                    # Display current EAR values
                    cv2.putText(frame, f"Current EAR: {avg_ear:.3f}", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, f"Smooth EAR: {smooth_ear:.3f}", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Multi-level drowsiness detection (enhanced algorithm)
                    drowsiness_level = "AWAKE"
                    threshold_frames = 0
                    
                    if smooth_ear < self.EYE_AR_SEVERE_THRESH:
                        self.eye_closed_counter += 2  # Faster increment for severe cases
                        drowsiness_level = "SEVERE"
                        threshold_frames = self.SEVERE_FRAMES
                        color = (0, 0, 255)  # Red
                        cv2.putText(frame, f"😴 SEVERE DROWSINESS: {self.eye_closed_counter}/{threshold_frames}", 
                                  (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        
                    elif smooth_ear < self.EYE_AR_MODERATE_THRESH:
                        self.eye_closed_counter += 1
                        drowsiness_level = "MODERATE"
                        threshold_frames = self.MODERATE_FRAMES
                        color = (0, 165, 255)  # Orange
                        cv2.putText(frame, f"😪 MODERATE DROWSINESS: {self.eye_closed_counter}/{threshold_frames}", 
                                  (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        
                    elif smooth_ear < self.EYE_AR_LIGHT_THRESH:
                        self.eye_closed_counter += 1
                        drowsiness_level = "LIGHT"
                        threshold_frames = self.LIGHT_FRAMES
                        color = (0, 255, 255)  # Yellow
                        cv2.putText(frame, f"😌 LIGHT DROWSINESS: {self.eye_closed_counter}/{threshold_frames}", 
                                  (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        
                    else:
                        # Eyes are open - reset counter gradually
                        if self.eye_closed_counter > 0:
                            self.eye_closed_counter = max(0, self.eye_closed_counter - 3)
                        color = (0, 255, 0)  # Green
                        cv2.putText(frame, f"👁️ AWAKE: Counter={self.eye_closed_counter}", 
                                  (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    
                    # Check for alerts
                    alert_message = ""
                    if drowsiness_level == "SEVERE" and self.eye_closed_counter >= self.SEVERE_FRAMES:
                        alert_message = "🚨 DRIVER SLEEPING! 🚨"
                        alert_color = (0, 0, 255)
                        cv2.putText(frame, alert_message, (50, 180), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.2, alert_color, 3)
                        cv2.putText(frame, "WAKE UP IMMEDIATELY!", (50, 220), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, alert_color, 2)
                        print(f"⚠️  SLEEPING DETECTED! EAR={smooth_ear:.3f}, Frames={self.eye_closed_counter}")
                        
                    elif drowsiness_level == "MODERATE" and self.eye_closed_counter >= self.MODERATE_FRAMES:
                        alert_message = "⚠️ DROWSINESS ALERT! ⚠️"
                        alert_color = (0, 165, 255)
                        cv2.putText(frame, alert_message, (50, 180), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, alert_color, 2)
                        cv2.putText(frame, "Stay Alert!", (50, 210), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, alert_color, 2)
                        print(f"⚠️  MODERATE DROWSINESS! EAR={smooth_ear:.3f}, Frames={self.eye_closed_counter}")
                        
                    elif drowsiness_level == "LIGHT" and self.eye_closed_counter >= self.LIGHT_FRAMES:
                        alert_message = "😪 Light Drowsiness"
                        alert_color = (0, 255, 255)
                        cv2.putText(frame, alert_message, (50, 180), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.9, alert_color, 2)
                        print(f"💤 LIGHT DROWSINESS! EAR={smooth_ear:.3f}, Frames={self.eye_closed_counter}")
                    
                    # Display threshold reference
                    cv2.putText(frame, f"Severe<{self.EYE_AR_SEVERE_THRESH} | Mod<{self.EYE_AR_MODERATE_THRESH} | Light<{self.EYE_AR_LIGHT_THRESH}", 
                              (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Display status
                    status_text = f"Status: {drowsiness_level} | Counter: {self.eye_closed_counter}"
                    cv2.putText(frame, status_text, (10, 90), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            else:
                cv2.putText(frame, "No face detected", (10, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display instructions
            cv2.putText(frame, "Press 'q' to quit, 'r' to reset", (10, 470), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Enhanced Sleeping Detection Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.eye_closed_counter = 0
                self.ear_history.clear()
                print("🔄 Counters reset!")
        
        self.cap.release()
        cv2.destroyAllWindows()

def main():
    test = SleepingDetectionTest()
    test.run_test()

if __name__ == "__main__":
    main()
