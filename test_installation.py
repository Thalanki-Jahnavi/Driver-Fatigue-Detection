"""
Advanced Driver Safety System — Real-time Drowsiness & Distraction Detection with YOLO
Author: Advanced AI Safety System
Features:
- YOLO-based face and object detection
- MediaPipe for precise facial landmarks
- Eye closure detection with alarm
- Phone usage detection
- Head pose estimation
- Distraction alerts
- Real-time logging
Run: python main.py
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import datetime
import math
import pandas as pd
from collections import deque
import threading
import pygame
import os
from ultralytics import YOLO
import torch
from scipy.spatial import distance as dist
import warnings
warnings.filterwarnings("ignore")

# ---------- CONFIG / THRESHOLDS ----------
EYE_AR_THRESH = 0.23      # Eye aspect ratio threshold for closed eyes
EYE_AR_CONSEC_FRAMES = 20 # Consecutive frames for drowsiness detection (reduced for faster detection)
MOUTH_AR_THRESH = 0.65    # Mouth aspect ratio for yawning
MOUTH_AR_CONSEC = 15      # Consecutive frames for yawning

# Head pose thresholds - more lenient for normal driving
HEAD_YAW_THRESH = 40.0    # Head turn threshold (degrees) - allows mirror checking
HEAD_PITCH_DOWN_THRESH = 30.0  # Head pitch down threshold (looking down at phone/dashboard)
HEAD_PITCH_UP_THRESH = 25.0    # Head pitch up threshold
HEAD_TURN_ALERT_FRAMES = 150   # 5 seconds at 30fps for head turn alert
HEAD_DOWN_ALERT_FRAMES = 180   # 6 seconds at 30fps for head down alert

# Face detection
NO_FACE_ALERT_FRAMES = 90      # 3 seconds without face detection
FACE_DETECTION_TIMEOUT = 150   # 5 seconds total timeout

# Distraction detection
BRIEF_GLANCE_FRAMES = 60   # Allow brief glances (2 seconds) for mirror checking
SUSTAINED_TURN_FRAMES = 150 # Alert after 5 seconds of continuous head turn

PHONE_CONFIDENCE_THRESH = 0.6  # YOLO confidence for phone detection
ALARM_REPEAT_INTERVAL = 3.0  # Seconds between alarms
LOG_CSV = "driver_safety_log.csv"

# Alarm control
ALARM_ENABLED = True  # Global alarm control

# Initialize pygame for audio
pygame.mixer.init()

class AdvancedDriverSafetySystem:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize YOLO models
        try:
            self.yolo_model = YOLO('yolov8n.pt')  # Lightweight YOLO model
            print("YOLO model loaded successfully")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.yolo_model = None
        
        # Face landmarks indices
        self.LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        
        # Head pose landmarks
        self.HEAD_POSE_POINTS = {
            "nose_tip": 1,
            "chin": 152,
            "left_eye_corner": 33,
            "right_eye_corner": 263,
            "left_mouth": 61,
            "right_mouth": 291
        }
        
        # 3D model points for head pose estimation
        self.model_points = np.array([
            (0.0, 0.0, 0.0),         # Nose tip
            (0.0, -63.6, -12.5),     # Chin
            (-43.3, 32.7, -26.0),    # Left eye corner
            (43.3, 32.7, -26.0),     # Right eye corner
            (-28.9, -28.9, -24.1),   # Left mouth corner
            (28.9, -28.9, -24.1)     # Right mouth corner
        ], dtype=np.float64)
        
        # Counters and timers
        self.eye_closed_counter = 0
        self.mouth_open_counter = 0
        self.head_turn_counter = 0        # Counter for sustained head turns
        self.head_down_counter = 0        # Counter for head down (looking at phone/dashboard)
        self.no_face_counter = 0          # Counter for no face detected
        self.brief_glance_counter = 0     # Counter for brief glances
        self.looking_straight_counter = 0 # Counter for looking straight ahead
        self.last_alarm_time = 0
        self.last_drowsy_alarm = 0        # Separate timer for drowsiness alarms
        self.last_distraction_alarm = 0   # Separate timer for distraction alarms
        self.last_no_face_alarm = 0       # Timer for no face alarms
        self.yaw_window = deque(maxlen=15) # Increased window for smoother detection
        
        # State tracking
        self.is_brief_glance = False
        self.is_sustained_turn = False
        self.is_head_down = False
        self.face_detected_recently = True
        self.calibration_frames = 30      # Frames to calibrate normal position
        self.calibrated = False
        self.baseline_yaw = 0
        self.baseline_pitch = 0
        
        # Alarm control
        self.alarm_enabled = ALARM_ENABLED
        self.show_controls = True
        
        # Create alarm sound
        self.create_alarm_sound()
        
        # Initialize CSV logging
        self.init_logging()
    
    def create_alarm_sound(self):
        """Create alarm sound using numpy and pygame"""
        try:
            from scipy.io.wavfile import write
            import numpy as np
            
            # Generate alarm sound
            sample_rate = 44100
            duration = 1.0
            frequency = 880  # A5 note
            
            t = np.linspace(0, duration, int(sample_rate * duration))
            # Create a beeping pattern
            alarm_wave = np.sin(2 * np.pi * frequency * t) * 0.5
            
            # Add some modulation for urgency
            modulation = np.sin(2 * np.pi * 10 * t)
            alarm_wave = alarm_wave * (0.5 + 0.5 * modulation)
            
            # Convert to 16-bit integers
            alarm_wave = (alarm_wave * 32767).astype(np.int16)
            
            # Save alarm file
            write("alarm.wav", sample_rate, alarm_wave)
            print("Alarm sound created successfully")
            
        except Exception as e:
            print(f"Error creating alarm sound: {e}")
    
    def init_logging(self):
        """Initialize CSV logging"""
        if not os.path.exists(LOG_CSV):
            df = pd.DataFrame(columns=['timestamp', 'event_type', 'severity', 'details'])
            df.to_csv(LOG_CSV, index=False)
    
    def log_event(self, event_type, severity, details=""):
        """Log safety events to CSV"""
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
        """Play alarm sound with type-specific timing"""
        if not self.alarm_enabled:
            return
            
        current_time = time.time()
        
        if alarm_type == "drowsiness":
            if current_time - self.last_drowsy_alarm > 1.5:  # More frequent for drowsiness
                try:
                    if os.path.exists("alarm.wav"):
                        pygame.mixer.music.load("alarm.wav")
                        pygame.mixer.music.play()
                        self.last_drowsy_alarm = current_time
                        print("🚨 DROWSINESS ALARM TRIGGERED!")
                except Exception as e:
                    print(f"Drowsiness alarm error: {e}")
        
        elif alarm_type == "distraction":
            if current_time - self.last_distraction_alarm > ALARM_REPEAT_INTERVAL:
                try:
                    if os.path.exists("alarm.wav"):
                        pygame.mixer.music.load("alarm.wav")
                        pygame.mixer.music.play()
                        self.last_distraction_alarm = current_time
                        print("⚠️ DISTRACTION ALARM TRIGGERED!")
                except Exception as e:
                    print(f"Distraction alarm error: {e}")
        
        elif alarm_type == "no_face":
            if current_time - self.last_no_face_alarm > 2.0:  # Frequent for safety
                try:
                    if os.path.exists("alarm.wav"):
                        pygame.mixer.music.load("alarm.wav")
                        pygame.mixer.music.play()
                        self.last_no_face_alarm = current_time
                        print("👤 NO FACE DETECTED ALARM!")
                except Exception as e:
                    print(f"No face alarm error: {e}")
        
        else:  # General alarm
            if current_time - self.last_alarm_time > ALARM_REPEAT_INTERVAL:
                try:
                    if os.path.exists("alarm.wav"):
                        pygame.mixer.music.load("alarm.wav")
                        pygame.mixer.music.play()
                        self.last_alarm_time = current_time
                        print("🔔 GENERAL ALARM TRIGGERED!")
                except Exception as e:
                    print(f"General alarm error: {e}")
    
    def toggle_alarm(self):
        """Toggle alarm on/off"""
        self.alarm_enabled = not self.alarm_enabled
        status = "ENABLED" if self.alarm_enabled else "DISABLED"
        print(f"🔊 Alarms {status}")
        return self.alarm_enabled
    
    def calculate_ear(self, landmarks, eye_points, frame_w, frame_h):
        """Calculate Eye Aspect Ratio"""
        try:
            # Convert normalized coordinates to pixel coordinates
            eye_landmarks = []
            for point in eye_points:
                x = int(landmarks[point].x * frame_w)
                y = int(landmarks[point].y * frame_h)
                eye_landmarks.append([x, y])
            
            eye_landmarks = np.array(eye_landmarks)
            
            # Calculate vertical distances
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
        """Calculate Mouth Aspect Ratio"""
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
    
    def get_head_pose(self, landmarks, frame_w, frame_h):
        """Calculate head pose angles"""
        try:
            # Get 2D image points
            image_points = []
            for key in ["nose_tip", "chin", "left_eye_corner", "right_eye_corner", "left_mouth", "right_mouth"]:
                point_idx = self.HEAD_POSE_POINTS[key]
                landmark = landmarks[point_idx]
                image_points.append([landmark.x * frame_w, landmark.y * frame_h])
            
            image_points = np.array(image_points, dtype=np.float64)
            
            # Camera matrix
            focal_length = frame_w
            center = (frame_w / 2, frame_h / 2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)
            
            dist_coeffs = np.zeros((4, 1))
            
            # Solve PnP
            success, rotation_vector, translation_vector = cv2.solvePnP(
                self.model_points, image_points, camera_matrix, dist_coeffs
            )
            
            if success:
                # Convert rotation vector to rotation matrix
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                
                # Calculate Euler angles
                sy = math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
                singular = sy < 1e-6
                
                if not singular:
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
    
    def detect_objects_yolo(self, frame):
        """Detect objects using YOLO (phones, etc.)"""
        detections = {'phone': False, 'confidence': 0.0}
        
        if self.yolo_model is None:
            return detections
        
        try:
            results = self.yolo_model(frame, verbose=False)
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get class name and confidence
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        class_name = self.yolo_model.names[cls]
                        
                        # Check for phone/cell phone detection
                        if class_name.lower() in ['cell phone', 'phone'] and conf > PHONE_CONFIDENCE_THRESH:
                            detections['phone'] = True
                            detections['confidence'] = conf
                            
                            # Draw bounding box
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(frame, f'Phone: {conf:.2f}', (x1, y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
        except Exception as e:
            print(f"YOLO detection error: {e}")
        
        return detections
    
    def run(self):
        """Main execution loop"""
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Cannot access camera")
            return
        
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Initialize MediaPipe
        with self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh, \
        self.mp_hands.Hands(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            max_num_hands=2
        ) as hands:
            
            print("🚗 Driver Safety System Started Successfully!")
            print("📋 Features Active:")
            print("  • Drowsiness Detection (Eye Closure)")
            print("  • Yawning Detection")
            print("  • Head Turn Monitoring (5s alert)")
            print("  • Head Down Detection (6s alert)")
            print("  • No Face Detection")
            print("  • Phone Usage Detection")
            print("🎮 Controls: Press 'H' for help, 'A' to toggle alarm, 'Q' to quit")
            print("📍 Please look straight ahead for calibration...")
            print("-" * 60)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)  # Mirror the image
                frame_h, frame_w = frame.shape[:2]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process with MediaPipe
                face_results = face_mesh.process(rgb_frame)
                hand_results = hands.process(rgb_frame)
                
                # YOLO object detection
                yolo_detections = self.detect_objects_yolo(frame)
                
                # Initialize status variables
                drowsy = False
                distracted = False
                
                # Process face landmarks
                if face_results.multi_face_landmarks:
                    self.face_detected_recently = True
                    self.no_face_counter = 0  # Reset no face counter
                    
                    face_landmarks = face_results.multi_face_landmarks[0]
                    
                    # Draw face mesh
                    self.mp_drawing.draw_landmarks(
                        frame, face_landmarks, self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(
                            color=(0, 255, 0), thickness=1
                        )
                    )
                    
                    # Calculate EAR for both eyes
                    left_ear = self.calculate_ear(face_landmarks.landmark, self.LEFT_EYE[:6], frame_w, frame_h)
                    right_ear = self.calculate_ear(face_landmarks.landmark, self.RIGHT_EYE[:6], frame_w, frame_h)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    # Calculate MAR
                    mar = self.calculate_mar(face_landmarks.landmark, self.MOUTH, frame_w, frame_h)
                    
                    # Get head pose
                    pitch, yaw, roll = self.get_head_pose(face_landmarks.landmark, frame_w, frame_h)
                    self.yaw_window.append(yaw)
                    smooth_yaw = np.mean(self.yaw_window)
                    
                    # Calibration phase - establish baseline for first 30 frames
                    if not self.calibrated:
                        if len(self.yaw_window) >= self.calibration_frames:
                            self.baseline_yaw = np.mean(list(self.yaw_window)[-self.calibration_frames:])
                            self.baseline_pitch = pitch
                            self.calibrated = True
                            print(f"Calibrated! Baseline - Yaw: {self.baseline_yaw:.1f}°, Pitch: {self.baseline_pitch:.1f}°")
                    
                    # Calculate relative angles from baseline
                    relative_yaw = abs(smooth_yaw - self.baseline_yaw) if self.calibrated else abs(smooth_yaw)
                    relative_pitch = abs(pitch - self.baseline_pitch) if self.calibrated else abs(pitch)
                    
                    # Display metrics with debug info
                    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, f"MAR: {mar:.3f}", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame, f"Rel Yaw: {relative_yaw:.1f}° Pitch: {relative_pitch:.1f}°", (10, 90), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Show face detection status
                    cv2.putText(frame, "✅ FACE DETECTED", (10, 120), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    if not self.calibrated:
                        cv2.putText(frame, "CALIBRATING... Look straight ahead", (50, 150), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    
                    # Eye closure detection (improved drowsiness detection)
                    if avg_ear < EYE_AR_THRESH:
                        self.eye_closed_counter += 1
                        # Show immediate feedback for eye closure
                        cv2.putText(frame, f"Eyes closing... {self.eye_closed_counter}/{EYE_AR_CONSEC_FRAMES}", (10, 140), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    else:
                        if self.eye_closed_counter > 0:
                            self.eye_closed_counter -= 1  # Gradual decrease instead of immediate reset
                    
                    # Drowsiness alert with improved sensitivity
                    if self.eye_closed_counter >= EYE_AR_CONSEC_FRAMES:
                        drowsy = True
                        cv2.putText(frame, "🚨 DROWSINESS ALERT! 🚨", (50, 150), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                        cv2.putText(frame, "WAKE UP! EYES CLOSED TOO LONG!", (50, 180), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                        cv2.putText(frame, f"Eye closure: {self.eye_closed_counter/30:.1f}s", (50, 210), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        self.play_alarm("drowsiness")
                        self.log_event("drowsiness", "HIGH", f"EAR={avg_ear:.3f}, frames={self.eye_closed_counter}")
                    
                    # Early warning for drowsiness (eyes getting heavy)
                    elif self.eye_closed_counter > EYE_AR_CONSEC_FRAMES // 2:
                        cv2.putText(frame, "😴 Getting drowsy... Stay alert!", (50, 140), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
                    
                    # Yawning detection (improved sensitivity)
                    if mar > MOUTH_AR_THRESH:
                        self.mouth_open_counter += 1
                    else:
                        if self.mouth_open_counter > 0:
                            self.mouth_open_counter -= 1  # Gradual decrease
                    
                    if self.mouth_open_counter >= MOUTH_AR_CONSEC:
                        cv2.putText(frame, "😴 YAWNING DETECTED! 😴", (50, 220), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
                        cv2.putText(frame, "Driver appears tired!", (50, 250), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                        self.play_alarm("general")
                        self.log_event("yawning", "MEDIUM", f"MAR={mar:.3f}, frames={self.mouth_open_counter}")
                        self.mouth_open_counter = 0  # Reset after detection
                    
                    # Improved head pose distraction detection
                    if self.calibrated:
                        # Check if looking straight ahead (within reasonable range)
                        looking_straight = (relative_yaw < HEAD_YAW_THRESH * 0.6 and 
                                          relative_pitch < HEAD_PITCH_UP_THRESH * 0.6)
                        
                        # Check for head down (looking at phone/dashboard)
                        head_down = (relative_pitch > HEAD_PITCH_DOWN_THRESH)
                        
                        # Check for significant head turn (left/right)
                        significant_turn = (relative_yaw > HEAD_YAW_THRESH)
                        
                        if looking_straight:
                            self.looking_straight_counter += 1
                            self.head_turn_counter = 0
                            self.head_down_counter = 0
                            self.brief_glance_counter = 0
                            self.is_brief_glance = False
                            self.is_sustained_turn = False
                            self.is_head_down = False
                        
                        elif head_down:
                            # Head down detection (looking at phone/dashboard)
                            self.head_down_counter += 1
                            self.looking_straight_counter = 0
                            
                            if self.head_down_counter >= HEAD_DOWN_ALERT_FRAMES:
                                self.is_head_down = True
                                distracted = True
                                cv2.putText(frame, "📱 HEAD DOWN ALERT! 📱", (50, 280), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                                cv2.putText(frame, "STOP LOOKING AT PHONE/DASHBOARD!", (50, 310), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                cv2.putText(frame, f"Head down: {self.head_down_counter/30:.1f}s", (50, 340), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                                self.play_alarm("distraction")
                                self.log_event("head_down", "HIGH", 
                                             f"pitch={relative_pitch:.1f}, duration={self.head_down_counter}")
                        
                        elif significant_turn:
                            # Head turn detection (left/right)
                            self.looking_straight_counter = 0
                            self.head_turn_counter += 1
                            self.head_down_counter = 0
                            
                            # Brief glance (acceptable for mirror checking)
                            if self.head_turn_counter < BRIEF_GLANCE_FRAMES:
                                self.is_brief_glance = True
                                cv2.putText(frame, "👀 Brief glance detected", (10, 120), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                            
                            # Sustained turn (concerning)
                            elif self.head_turn_counter >= HEAD_TURN_ALERT_FRAMES:
                                self.is_sustained_turn = True
                                distracted = True
                                cv2.putText(frame, "⚠️ HEAD TURN ALERT! ⚠️", (50, 370), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
                                cv2.putText(frame, "HEAD TURNED AWAY TOO LONG!", (50, 400), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                                cv2.putText(frame, f"Turn duration: {self.head_turn_counter/30:.1f}s", (50, 430), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                                self.play_alarm("distraction")
                                self.log_event("head_turn", "HIGH", 
                                             f"rel_yaw={relative_yaw:.1f}, duration={self.head_turn_counter}")
                        
                        else:
                            # Gradual return to center
                            if self.head_turn_counter > 0:
                                self.head_turn_counter -= 1
                            if self.head_down_counter > 0:
                                self.head_down_counter -= 1
                
                # Hand detection for phone usage
                if hand_results.multi_hand_landmarks:
                    for hand_landmarks in hand_results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                        )
                
                # Handle no face detection case (this should be separate from the face detection if-else)
                if not face_results.multi_face_landmarks:  # No face detected
                    self.face_detected_recently = False
                    self.no_face_counter += 1
                    
                    cv2.putText(frame, "❌ NO FACE DETECTED", (50, 50), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.putText(frame, "Please position yourself in front of camera", (50, 80), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, f"No face time: {self.no_face_counter/30:.1f}s", (50, 110), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    
                    # Trigger alarm after sustained no face detection
                    if self.no_face_counter >= NO_FACE_ALERT_FRAMES:
                        cv2.putText(frame, "🚨 DRIVER NOT DETECTED! 🚨", (50, 140), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                        self.play_alarm("no_face")
                        self.log_event("no_face", "HIGH", f"no_face_duration={self.no_face_counter}")
                    
                    # Reset all other counters when no face is detected
                    self.eye_closed_counter = 0
                    self.mouth_open_counter = 0
                    self.head_turn_counter = 0
                    self.head_down_counter = 0
                    
                    # Set status variables
                    drowsy = False
                    distracted = False
                
                # Phone detection alert
                if yolo_detections['phone']:
                    cv2.putText(frame, "📱 PHONE DETECTED! 📱", (50, 370), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
                    cv2.putText(frame, f"PUT PHONE AWAY! Conf: {yolo_detections['confidence']:.2f}", (50, 400), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    self.play_alarm("distraction")
                    self.log_event("phone_usage", "HIGH", f"confidence={yolo_detections['confidence']:.2f}")
                
                # Enhanced status indicators with alarm control
                status_y = frame_h - 120
                
                # Show controls
                if self.show_controls:
                    cv2.putText(frame, "Controls: [A] Toggle Alarm | [C] Hide Controls | [Q] Quit", (10, frame_h - 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Alarm status indicator
                alarm_status = "ON" if self.alarm_enabled else "OFF"
                alarm_color = (0, 255, 0) if self.alarm_enabled else (0, 0, 255)
                cv2.putText(frame, f"🔊 Alarm: {alarm_status}", (frame_w - 150, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, alarm_color, 2)
                
                # Main status display
                if not self.face_detected_recently and self.no_face_counter >= NO_FACE_ALERT_FRAMES:
                    cv2.rectangle(frame, (10, status_y), (300, status_y + 40), (0, 0, 255), -1)
                    cv2.putText(frame, "STATUS: NO DRIVER DETECTED!", (15, status_y + 25), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                elif drowsy:
                    cv2.rectangle(frame, (10, status_y), (300, status_y + 40), (0, 0, 255), -1)
                    cv2.putText(frame, "STATUS: DROWSY - WAKE UP!", (15, status_y + 25), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                elif distracted or self.is_head_down:
                    status_text = "HEAD DOWN TOO LONG!" if self.is_head_down else "DISTRACTED"
                    cv2.rectangle(frame, (10, status_y), (300, status_y + 40), (0, 165, 255), -1)
                    cv2.putText(frame, f"STATUS: {status_text}", (15, status_y + 25), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                elif self.is_brief_glance:
                    cv2.rectangle(frame, (10, status_y), (300, status_y + 40), (255, 255, 0), -1)
                    cv2.putText(frame, "STATUS: CHECKING MIRRORS", (15, status_y + 25), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                elif not self.calibrated:
                    cv2.rectangle(frame, (10, status_y), (300, status_y + 40), (0, 255, 255), -1)
                    cv2.putText(frame, "STATUS: CALIBRATING...", (15, status_y + 25), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                else:
                    cv2.rectangle(frame, (10, status_y), (300, status_y + 40), (0, 255, 0), -1)
                    cv2.putText(frame, "STATUS: ALERT & FOCUSED", (15, status_y + 25), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                # Add timestamp
                timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                cv2.putText(frame, timestamp, (frame_w - 100, 30), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow("Advanced Driver Safety System", frame)
                
                # Enhanced keyboard controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or Esc
                    break
                elif key == ord('a') or key == ord('A'):  # Toggle alarm
                    self.toggle_alarm()
                elif key == ord('c') or key == ord('C'):  # Toggle controls display
                    self.show_controls = not self.show_controls
                elif key == ord('r') or key == ord('R'):  # Reset calibration
                    self.calibrated = False
                    self.yaw_window.clear()
                    print("🔄 Calibration reset. Look straight ahead.")
                elif key == ord('s') or key == ord('S'):  # Save current settings
                    print("💾 Settings saved (feature not implemented)")
                elif key == ord('h') or key == ord('H'):  # Show help
                    print("\n" + "="*50)
                    print("KEYBOARD CONTROLS:")
                    print("A - Toggle alarm on/off")
                    print("C - Toggle controls display")
                    print("R - Reset calibration")
                    print("H - Show this help")
                    print("Q/ESC - Quit application")
                    print("="*50)
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        print("Driver Safety System stopped.")

def main():
    """Main function"""
    try:
        print("Initializing Advanced Driver Safety System...")
        system = AdvancedDriverSafetySystem()
        system.run()
    except KeyboardInterrupt:
        print("\nSystem interrupted by user.")
    except Exception as e:
        print(f"System error: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
