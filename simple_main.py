"""
Simple Driver Safety System (without YOLO for faster testing)
Features: Eye closure, yawning, head pose detection
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import datetime
import math
import pandas as pd
from collections import deque
import os

# ---------- CONFIG / THRESHOLDS ----------
EYE_AR_THRESH = 0.23
EYE_AR_CONSEC_FRAMES = 20
MOUTH_AR_THRESH = 0.65
MOUTH_AR_CONSEC = 15

HEAD_YAW_THRESH = 40.0
HEAD_PITCH_DOWN_THRESH = 30.0
HEAD_PITCH_UP_THRESH = 25.0
HEAD_TURN_ALERT_FRAMES = 150  # 5 seconds
HEAD_DOWN_ALERT_FRAMES = 180  # 6 seconds

NO_FACE_ALERT_FRAMES = 90  # 3 seconds

LOG_CSV = "driver_safety_log.csv"
ALARM_ENABLED = True

class SimpleDriverSafetySystem:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Face landmarks indices
        self.LEFT_EYE = [33, 7, 163, 144, 145, 153]
        self.RIGHT_EYE = [362, 382, 381, 380, 374, 373]
        self.MOUTH = [61, 146, 91, 181, 84, 17]
        
        # Head pose landmarks
        self.HEAD_POSE_POINTS = {
            "nose_tip": 1,
            "chin": 152,
            "left_eye_corner": 33,
            "right_eye_corner": 263,
            "left_mouth": 61,
            "right_mouth": 291
        }
        
        # 3D model points
        self.model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1)
        ], dtype=np.float64)
        
        # Counters
        self.eye_closed_counter = 0
        self.mouth_open_counter = 0
        self.head_turn_counter = 0
        self.head_down_counter = 0
        self.no_face_counter = 0
        self.last_alarm_time = 0
        self.yaw_window = deque(maxlen=15)
        
        # State
        self.face_detected_recently = True
        self.calibrated = False
        self.baseline_yaw = 0
        self.baseline_pitch = 0
        self.alarm_enabled = ALARM_ENABLED
        
        # Initialize logging
        self.init_logging()
    
    def init_logging(self):
        if not os.path.exists(LOG_CSV):
            df = pd.DataFrame(columns=['timestamp', 'event_type', 'severity', 'details'])
            df.to_csv(LOG_CSV, index=False)
    
    def log_event(self, event_type, severity, details=""):
        try:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            new_row = pd.DataFrame([{
                'timestamp': timestamp,
                'event_type': event_type,
                'severity': severity,
                'details': details
            }])
            new_row.to_csv(LOG_CSV, mode='a', header=False, index=False)
        except Exception as e:
            print(f"Logging error: {e}")
    
    def play_alarm(self, alarm_type="general"):
        if not self.alarm_enabled:
            return
        
        current_time = time.time()
        if current_time - self.last_alarm_time > 2.0:
            print(f"🚨 {alarm_type.upper()} ALARM!")
            # You can add actual sound here if needed
            self.last_alarm_time = current_time
    
    def calculate_ear(self, landmarks, eye_points, frame_w, frame_h):
        try:
            eye_landmarks = []
            for point in eye_points:
                x = int(landmarks[point].x * frame_w)
                y = int(landmarks[point].y * frame_h)
                eye_landmarks.append([x, y])
            
            eye_landmarks = np.array(eye_landmarks)
            A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
            B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
            C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
            
            if C > 0:
                return (A + B) / (2.0 * C)
            return 0.0
        except:
            return 0.0
    
    def calculate_mar(self, landmarks, mouth_points, frame_w, frame_h):
        try:
            mouth_landmarks = []
            for point in mouth_points[:4]:
                x = int(landmarks[point].x * frame_w)
                y = int(landmarks[point].y * frame_h)
                mouth_landmarks.append([x, y])
            
            mouth_landmarks = np.array(mouth_landmarks)
            A = np.linalg.norm(mouth_landmarks[0] - mouth_landmarks[1])
            B = np.linalg.norm(mouth_landmarks[2] - mouth_landmarks[3])
            
            if B > 0:
                return A / B
            return 0.0
        except:
            return 0.0
    
    def get_head_pose(self, landmarks, frame_w, frame_h):
        try:
            image_points = []
            for key in ["nose_tip", "chin", "left_eye_corner", "right_eye_corner", "left_mouth", "right_mouth"]:
                point_idx = self.HEAD_POSE_POINTS[key]
                landmark = landmarks[point_idx]
                image_points.append([landmark.x * frame_w, landmark.y * frame_h])
            
            image_points = np.array(image_points, dtype=np.float64)
            
            focal_length = frame_w
            center = (frame_w / 2, frame_h / 2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)
            
            dist_coeffs = np.zeros((4, 1))
            
            success, rotation_vector, translation_vector = cv2.solvePnP(
                self.model_points, image_points, camera_matrix, dist_coeffs
            )
            
            if success:
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                sy = math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
                
                if sy > 1e-6:
                    pitch = math.degrees(math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2]))
                    yaw = math.degrees(math.atan2(-rotation_matrix[2, 0], sy))
                    roll = math.degrees(math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))
                else:
                    pitch = math.degrees(math.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1]))
                    yaw = math.degrees(math.atan2(-rotation_matrix[2, 0], sy))
                    roll = 0
                
                return pitch, yaw, roll
        except Exception as e:
            print(f"Head pose error: {e}")
        
        return 0, 0, 0
    
    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Cannot access camera")
            return
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        with self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh:
            
            print("🚗 Simple Driver Safety System Started!")
            print("Features: Eye Closure, Yawning, Head Pose")
            print("Controls: 'A' to toggle alarm, 'Q' to quit")
            print("Look straight ahead for calibration...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                frame_h, frame_w = frame.shape[:2]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                face_results = face_mesh.process(rgb_frame)
                
                drowsy = False
                distracted = False
                
                if face_results.multi_face_landmarks:
                    self.face_detected_recently = True
                    self.no_face_counter = 0
                    
                    face_landmarks = face_results.multi_face_landmarks[0]
                    
                    # Draw face mesh
                    self.mp_drawing.draw_landmarks(
                        frame, face_landmarks, self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(0, 255, 0), thickness=1
                        )
                    )
                    
                    # Calculate metrics
                    left_ear = self.calculate_ear(face_landmarks.landmark, self.LEFT_EYE, frame_w, frame_h)
                    right_ear = self.calculate_ear(face_landmarks.landmark, self.RIGHT_EYE, frame_w, frame_h)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    mar = self.calculate_mar(face_landmarks.landmark, self.MOUTH, frame_w, frame_h)
                    pitch, yaw, roll = self.get_head_pose(face_landmarks.landmark, frame_w, frame_h)
                    
                    self.yaw_window.append(yaw)
                    smooth_yaw = np.mean(self.yaw_window)
                    
                    # Calibration
                    if not self.calibrated:
                        if len(self.yaw_window) >= 30:
                            self.baseline_yaw = np.mean(list(self.yaw_window)[-30:])
                            self.baseline_pitch = pitch
                            self.calibrated = True
                            print(f"Calibrated! Baseline - Yaw: {self.baseline_yaw:.1f}°")
                    
                    relative_yaw = abs(smooth_yaw - self.baseline_yaw) if self.calibrated else abs(smooth_yaw)
                    relative_pitch = abs(pitch - self.baseline_pitch) if self.calibrated else abs(pitch)
                    
                    # Display metrics
                    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, f"MAR: {mar:.3f}", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, f"Yaw: {relative_yaw:.1f}° Pitch: {relative_pitch:.1f}°", (10, 90), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, "✅ FACE DETECTED", (10, 120), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    if not self.calibrated:
                        cv2.putText(frame, "CALIBRATING...", (50, 150), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    
                    # Eye closure detection
                    if avg_ear < EYE_AR_THRESH:
                        self.eye_closed_counter += 1
                        cv2.putText(frame, f"Eyes closing... {self.eye_closed_counter}/{EYE_AR_CONSEC_FRAMES}", (10, 150), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    else:
                        if self.eye_closed_counter > 0:
                            self.eye_closed_counter -= 1
                    
                    if self.eye_closed_counter >= EYE_AR_CONSEC_FRAMES:
                        drowsy = True
                        cv2.putText(frame, "🚨 DROWSINESS ALERT! 🚨", (50, 180), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                        self.play_alarm("drowsiness")
                        self.log_event("drowsiness", "HIGH", f"EAR={avg_ear:.3f}")
                    
                    # Yawning detection
                    if mar > MOUTH_AR_THRESH:
                        self.mouth_open_counter += 1
                    else:
                        if self.mouth_open_counter > 0:
                            self.mouth_open_counter -= 1
                    
                    if self.mouth_open_counter >= MOUTH_AR_CONSEC:
                        cv2.putText(frame, "😴 YAWNING DETECTED!", (50, 220), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
                        self.play_alarm("yawning")
                        self.log_event("yawning", "MEDIUM", f"MAR={mar:.3f}")
                        self.mouth_open_counter = 0
                    
                    # Head pose detection
                    if self.calibrated:
                        head_down = (relative_pitch > HEAD_PITCH_DOWN_THRESH)
                        significant_turn = (relative_yaw > HEAD_YAW_THRESH)
                        
                        if head_down:
                            self.head_down_counter += 1
                            if self.head_down_counter >= HEAD_DOWN_ALERT_FRAMES:
                                distracted = True
                                cv2.putText(frame, "📱 HEAD DOWN ALERT!", (50, 260), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                                self.play_alarm("head_down")
                        
                        elif significant_turn:
                            self.head_turn_counter += 1
                            if self.head_turn_counter >= HEAD_TURN_ALERT_FRAMES:
                                distracted = True
                                cv2.putText(frame, "⚠️ HEAD TURN ALERT!", (50, 300), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
                                self.play_alarm("head_turn")
                        
                        else:
                            if self.head_turn_counter > 0:
                                self.head_turn_counter -= 1
                            if self.head_down_counter > 0:
                                self.head_down_counter -= 1
                
                # No face detection
                if not face_results.multi_face_landmarks:
                    self.face_detected_recently = False
                    self.no_face_counter += 1
                    
                    cv2.putText(frame, "❌ NO FACE DETECTED", (50, 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.putText(frame, f"No face: {self.no_face_counter/30:.1f}s", (50, 80), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    
                    if self.no_face_counter >= NO_FACE_ALERT_FRAMES:
                        cv2.putText(frame, "🚨 DRIVER NOT DETECTED!", (50, 110), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                        self.play_alarm("no_face")
                    
                    self.eye_closed_counter = 0
                    self.mouth_open_counter = 0
                    self.head_turn_counter = 0
                    self.head_down_counter = 0
                
                # Status display
                status_y = frame_h - 60
                alarm_status = "ON" if self.alarm_enabled else "OFF"
                cv2.putText(frame, f"Alarm: {alarm_status}", (frame_w - 120, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self.alarm_enabled else (0, 0, 255), 2)
                
                if not self.face_detected_recently and self.no_face_counter >= NO_FACE_ALERT_FRAMES:
                    status_text = "NO DRIVER"
                    color = (0, 0, 255)
                elif drowsy:
                    status_text = "DROWSY"
                    color = (0, 0, 255)
                elif distracted:
                    status_text = "DISTRACTED"
                    color = (0, 165, 255)
                else:
                    status_text = "ALERT"
                    color = (0, 255, 0)
                
                cv2.rectangle(frame, (10, status_y), (200, status_y + 30), color, -1)
                cv2.putText(frame, f"STATUS: {status_text}", (15, status_y + 20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow("Simple Driver Safety System", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('a') or key == ord('A'):
                    self.alarm_enabled = not self.alarm_enabled
                    print(f"Alarm {'ENABLED' if self.alarm_enabled else 'DISABLED'}")
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    try:
        system = SimpleDriverSafetySystem()
        system.run()
    except KeyboardInterrupt:
        print("\nSystem stopped by user.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
