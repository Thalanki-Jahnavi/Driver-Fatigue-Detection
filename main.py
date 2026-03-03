"""
═══════════════════════════════════════════════════════════════════════════════
    ADVANCED DRIVER SAFETY SYSTEM - Real-time Drowsiness & Distraction Detection
    Final Year Project - Computer Vision & AI-Based Driver Monitoring System
═══════════════════════════════════════════════════════════════════════════════

Author: Advanced AI Safety System
Institution: Computer Science & Engineering Department
Project Type: Final Year B.Tech/M.Tech Project

FEATURES:
✓ Real-time Drowsiness Detection (Multi-level: Severe/Moderate/Light)
✓ Complete Yawn Cycle Analysis (Open→Peak→Close detection)
✓ Advanced Phone & Object Detection (YOLO v8)
✓ Head Pose Estimation & Distraction Monitoring
✓ Facial Landmark Detection (468 points - MediaPipe)
✓ Immediate No-Face Detection Alarm
✓ Professional UI Dashboard with Statistics
✓ Audio Alarm System with On/Off Controls
✓ Real-time Event Logging & Analytics
✓ Full Screen HD Display (1280x720)

TECHNOLOGIES:
• Computer Vision: OpenCV 4.11.0
• Deep Learning: YOLOv8n (Object Detection)
• Facial Analysis: MediaPipe 0.10.21
• Audio Processing: Pygame 2.2.0
• Framework: PyTorch 2.6.0

USAGE:
    python main.py

CONTROLS:
    'A' - Toggle Alarm On/Off
    'H' - Show Help
    'F' - Toggle Full Screen
    'Q' or 'ESC' - Exit System

═══════════════════════════════════════════════════════════════════════════════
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
import sys
warnings.filterwarnings("ignore")

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ═══════════════════════════════════════════════════════════════════════════════
# UI DASHBOARD CLASS - Professional Interface Design
# ═══════════════════════════════════════════════════════════════════════════════

class UIDashboard:
    """Professional UI Dashboard for Driver Safety System"""
    
    def __init__(self, frame_width=1280, frame_height=720):
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Color scheme (BGR format)
        self.colors = {
            'bg_dark': (40, 40, 40),
            'bg_panel': (60, 60, 60),
            'text_white': (255, 255, 255),
            'text_gray': (180, 180, 180),
            'success': (0, 255, 0),
            'warning': (0, 165, 255),
            'danger': (0, 0, 255),
            'info': (255, 200, 0),
            'border': (100, 100, 100)
        }
        
        # Panel positions
        self.top_panel_height = 140
        self.bottom_panel_height = 100
        self.side_panel_width = 280
        
    def draw_panel(self, frame, x, y, width, height, color, alpha=0.7):
        """Draw semi-transparent panel"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + width, y + height), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.rectangle(frame, (x, y), (x + width, y + height), self.colors['border'], 2)
        
    def draw_button(self, frame, x, y, width, height, text, active=True):
        """Draw interactive button"""
        color = self.colors['success'] if active else self.colors['danger']
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, -1)
        cv2.rectangle(frame, (x, y), (x + width, y + height), self.colors['text_white'], 2)
        
        # Center text in button
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = x + (width - text_size[0]) // 2
        text_y = y + (height + text_size[1]) // 2
        cv2.putText(frame, text, (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text_white'], 2)
        
    def draw_status_indicator(self, frame, x, y, label, value, status='normal'):
        """Draw status indicator with label and value"""
        color_map = {'normal': self.colors['success'], 
                    'warning': self.colors['warning'], 
                    'danger': self.colors['danger']}
        color = color_map.get(status, self.colors['info'])
        
        # Draw indicator circle
        cv2.circle(frame, (x, y), 8, color, -1)
        cv2.circle(frame, (x, y), 8, self.colors['text_white'], 2)
        
        # Draw label and value
        cv2.putText(frame, label, (x + 20, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text_gray'], 1)
        cv2.putText(frame, value, (x + 20, y + 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text_white'], 2)
        
    def draw_top_dashboard(self, frame, stats):
        """Draw top dashboard with system information"""
        # Top panel background
        self.draw_panel(frame, 0, 0, self.frame_width, self.top_panel_height, 
                       self.colors['bg_panel'], 0.85)
        
        # Title
        cv2.putText(frame, "DRIVER SAFETY MONITORING SYSTEM", (20, 35), 
                   cv2.FONT_HERSHEY_DUPLEX, 1.0, self.colors['text_white'], 2)
        cv2.putText(frame, "Real-time Drowsiness & Distraction Detection", (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text_gray'], 1)
        
        # Status indicators - Row 1
        self.draw_status_indicator(frame, 30, 95, "Eye Status", 
                                   stats.get('eye_status', 'Open'), 
                                   stats.get('eye_status_level', 'normal'))
        
        self.draw_status_indicator(frame, 220, 95, "Face", 
                                   stats.get('face_status', 'Detected'), 
                                   stats.get('face_status_level', 'normal'))
        
        self.draw_status_indicator(frame, 360, 95, "Distraction", 
                                   stats.get('distraction', 'None'), 
                                   stats.get('distraction_level', 'normal'))
        
        self.draw_status_indicator(frame, 540, 95, "Yawn Status", 
                                   stats.get('yawn_status', 'Normal'), 
                                   stats.get('yawn_level', 'normal'))
        
        # Alarm control button
        alarm_status = "ON" if stats.get('alarm_enabled', True) else "OFF"
        self.draw_button(frame, self.frame_width - 260, 15, 120, 45, 
                        f"Alarm: {alarm_status}", stats.get('alarm_enabled', True))
        
        # Full screen button
        self.draw_button(frame, self.frame_width - 130, 15, 110, 45, "Full Screen", True)
        
        # FPS counter
        cv2.putText(frame, f"FPS: {stats.get('fps', 0):.1f}", 
                   (self.frame_width - 260, 95), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['info'], 2)
        
        # Session time
        cv2.putText(frame, f"Time: {stats.get('session_time', '00:00')}", 
                   (self.frame_width - 130, 95), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['info'], 2)
        
    def draw_side_panel(self, frame, stats):
        """Draw side panel with detailed metrics"""
        # Right side panel background
        panel_x = self.frame_width - self.side_panel_width
        panel_y = self.top_panel_height + 10
        panel_height = self.frame_height - self.top_panel_height - self.bottom_panel_height - 20
        
        self.draw_panel(frame, panel_x, panel_y, self.side_panel_width, panel_height, 
                       self.colors['bg_panel'], 0.8)
        
        # Panel title
        cv2.putText(frame, "DETECTION METRICS", (panel_x + 15, panel_y + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text_white'], 2)
        
        # Metrics
        y_offset = panel_y + 65
        metrics = [
            ("EAR Value", f"{stats.get('ear', 0):.3f}"),
            ("MAR Value", f"{stats.get('mar', 0):.3f}"),
            ("Head Yaw", f"{stats.get('head_yaw', 0):.1f}°"),
            ("Head Pitch", f"{stats.get('head_pitch', 0):.1f}°"),
            ("", ""),
            ("STATISTICS", ""),
            ("Drowsy Events", str(stats.get('drowsy_count', 0))),
            ("Yawn Count", str(stats.get('yawn_count', 0))),
            ("Distractions", str(stats.get('distraction_count', 0))),
            ("No Face Alerts", str(stats.get('no_face_count', 0)))
        ]
        
        for i, (label, value) in enumerate(metrics):
            if label == "":
                y_offset += 10
                continue
            elif label == "STATISTICS":
                y_offset += 10
                cv2.line(frame, (panel_x + 15, y_offset), 
                        (panel_x + self.side_panel_width - 15, y_offset), 
                        self.colors['border'], 1)
                y_offset += 25
                cv2.putText(frame, label, (panel_x + 15, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['warning'], 2)
                y_offset += 10
            else:
                cv2.putText(frame, label, (panel_x + 15, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text_gray'], 1)
                cv2.putText(frame, value, (panel_x + self.side_panel_width - 80, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text_white'], 2)
            y_offset += 35
        
    def draw_bottom_controls(self, frame):
        """Draw bottom control panel"""
        # Bottom panel background
        panel_y = self.frame_height - self.bottom_panel_height
        self.draw_panel(frame, 0, panel_y, self.frame_width, self.bottom_panel_height, 
                       self.colors['bg_panel'], 0.85)
        
        # Control instructions
        cv2.putText(frame, "CONTROLS:", (20, panel_y + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text_white'], 2)
        
        controls = [
            ("'A' - Toggle Alarm", 20),
            ("'H' - Help", 250),
            ("'F' - Full Screen", 420),
            ("'Q/ESC' - Exit", 630)
        ]
        
        for text, x_pos in controls:
            cv2.putText(frame, text, (x_pos, panel_y + 65), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['info'], 1)
        
        # Project info
        cv2.putText(frame, "Final Year Project - Advanced Driver Safety System", 
                   (self.frame_width - 550, panel_y + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text_gray'], 1)
        cv2.putText(frame, "Computer Vision & AI-Based Monitoring", 
                   (self.frame_width - 500, panel_y + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text_gray'], 1)

# ═══════════════════════════════════════════════════════════════════════════════

# ---------- CONFIG / THRESHOLDS ----------
# Multi-level drowsiness detection - STRICTER for fully closed eyes only
EYE_AR_SEVERE_THRESH = 0.25    # For FULLY closed eyes (sleeping) - VERY strict
EYE_AR_MODERATE_THRESH = 0.20  # For very drowsy (almost fully closed)
EYE_AR_LIGHT_THRESH = 0.15     # For extremely drowsy (completely closed)

# Primary threshold for main detection - STRICTER
EYE_AR_THRESH = 0.22      # Much lower threshold for FULLY closed eyes only
EYE_AR_CONSEC_FRAMES = 15 # 0.5 seconds - fast detection for sleeping

# Different timing for different severity levels  
SEVERE_FRAMES = 10     # 0.33 seconds for severe drowsiness (sleeping)
MODERATE_FRAMES = 20   # 0.67 seconds for moderate drowsiness  
LIGHT_FRAMES = 30      # 1 second for light drowsiness

MOUTH_AR_THRESH = 0.6     # Very high threshold for full yawn detection
MOUTH_AR_CONSEC = 12      # Consecutive frames for yawning detection (0.4 seconds)
TALKING_THRESH = 0.25     # Lower threshold for normal talking
YAWN_DURATION_THRESH = 30 # Minimum frames for sustained yawn (1.0 seconds)
YAWN_INTENSITY_THRESH = 0.7   # Extremely high threshold for peak yawn intensity
YAWN_COMPLETION_THRESH = 0.3  # Threshold for yawn completion (mouth closing)

# Head pose thresholds - more lenient for normal driving
HEAD_YAW_THRESH = 40.0    # Head turn threshold (degrees) - allows mirror checking
HEAD_PITCH_DOWN_THRESH = 30.0  # Head pitch down threshold (looking down at phone/dashboard)
HEAD_PITCH_UP_THRESH = 25.0    # Head pitch up threshold
HEAD_TURN_ALERT_FRAMES = 150   # 5 seconds at 30fps for head turn alert
HEAD_DOWN_ALERT_FRAMES = 180   # 6 seconds at 30fps for head down alert

# Face detection
NO_FACE_ALERT_FRAMES = 30      # 1 second without face detection - IMMEDIATE alarm
FACE_DETECTION_TIMEOUT = 150   # 5 seconds total timeout

# Distraction detection
BRIEF_GLANCE_FRAMES = 60   # Allow brief glances (2 seconds) for mirror checking
SUSTAINED_TURN_FRAMES = 150 # Alert after 5 seconds of continuous head turn

PHONE_CONFIDENCE_THRESH = 0.3  # LOWERED for better detection - especially shoulder-held phones
PHONE_SIZE_THRESH = 15  # Minimum phone size in pixels
SHOULDER_PHONE_THRESH = 0.2  # Lower confidence for shoulder-held phones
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
        
        # Initialize YOLO models with advanced error handling
        self.yolo_model = None
        self.yolo_available = False
        
        try:
            print("🔄 Initializing YOLO model...")
            # Check if CUDA is available
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"🖥️ Using device: {device}")
            
            # Try to load YOLOv8 model
            self.yolo_model = YOLO('yolov8n.pt')
            self.yolo_model.to(device)
            self.yolo_available = True
            print("✅ YOLO model loaded successfully")
            print(f"📊 Model device: {self.yolo_model.device}")
            
        except ImportError as e:
            print(f"❌ YOLO Import Error: {e}")
            print("💡 Installing ultralytics...")
            os.system("pip install ultralytics")
            try:
                self.yolo_model = YOLO('yolov8n.pt')
                self.yolo_available = True
                print("✅ YOLO model loaded after installation")
            except Exception as e2:
                print(f"❌ YOLO still failed: {e2}")
                self.yolo_available = False
                
        except Exception as e:
            print(f"❌ YOLO Error: {e}")
            print("🔄 Continuing without YOLO (basic face detection only)")
            self.yolo_available = False
        
        # Face landmarks indices - EXACT same as working test file
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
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
        self.talking_counter = 0          # Counter for talking detection
        self.sustained_mouth_open = 0     # Counter for sustained mouth opening (yawning)
        # New yawn cycle detection variables
        self.yawn_peak_reached = False    # Track if yawn reached peak intensity
        self.yawn_cycle_started = False   # Track if yawn cycle has started
        self.max_yawn_intensity = 0.0     # Track maximum MAR during yawn
        self.yawn_completion_counter = 0  # Track mouth closing after yawn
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
        self.ear_history = deque(maxlen=10) # EAR history for smoothing like test file
        
        # State tracking
        self.is_brief_glance = False
        self.is_sustained_turn = False
        self.is_head_down = False
        self.face_detected_recently = True
        self.calibration_frames = 30      # Frames to calibrate normal position
        
        # Statistics tracking for UI Dashboard
        self.stats = {
            'drowsy_count': 0,
            'yawn_count': 0,
            'distraction_count': 0,
            'no_face_count': 0,
            'phone_detected_count': 0,
            'alarm_enabled': True,
            'session_start_time': time.time(),
            'fps': 0,
            'ear': 0,
            'mar': 0,
            'head_yaw': 0,
            'head_pitch': 0,
            'eye_status': 'Open',
            'eye_status_level': 'normal',
            'face_status': 'Detected',
            'face_status_level': 'normal',
            'distraction': 'None',
            'distraction_level': 'normal',
            'yawn_status': 'Normal',
            'yawn_level': 'normal'
        }
        
        # Initialize UI Dashboard
        self.ui_dashboard = UIDashboard(frame_width=1280, frame_height=720)
        self.calibrated = False
        self.baseline_yaw = 0
        self.baseline_pitch = 0
        self.fullscreen_enabled = True    # Enable full screen by default
        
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
        if not self.stats['alarm_enabled']:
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
            if current_time - self.last_no_face_alarm > 0.5:  # VERY frequent for safety - every 0.5 seconds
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
    
    def calculate_ear(self, landmarks, eye_indices):
        """Calculate Eye Aspect Ratio for given eye landmarks - Enhanced version from test file."""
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
        """Enhanced object detection using YOLO with improved phone detection for shoulder-held phones"""
        detections = {'phone': False, 'confidence': 0.0, 'objects': [], 'phone_position': 'unknown'}
        frame_h, frame_w = frame.shape[:2]
        
        if not self.yolo_available or self.yolo_model is None:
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
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        
                        # Calculate object size and position
                        obj_width = x2 - x1
                        obj_height = y2 - y1
                        obj_area = obj_width * obj_height
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        
                        # Add to detected objects list
                        detections['objects'].append({
                            'class': class_name,
                            'confidence': conf,
                            'box': [x1, y1, x2, y2],
                            'center': [center_x, center_y],
                            'size': obj_area
                        })
                        
                        # Enhanced phone detection with multiple strategies
                        is_phone = False
                        phone_type = ""
                        detection_threshold = PHONE_CONFIDENCE_THRESH
                        
                        # Strategy 1: Direct phone/cell phone detection
                        if class_name.lower() in ['cell phone', 'phone', 'mobile']:
                            is_phone = True
                            phone_type = "Direct Phone"
                            
                        # Strategy 2: Look for rectangular objects in phone-holding positions
                        elif class_name.lower() in ['remote', 'book', 'laptop'] and obj_area > PHONE_SIZE_THRESH * PHONE_SIZE_THRESH:
                            # Check if object is in typical phone positions
                            is_in_shoulder_area = (center_x < frame_w * 0.4 or center_x > frame_w * 0.6) and center_y < frame_h * 0.7
                            aspect_ratio = obj_height / max(obj_width, 1)
                            
                            # Phone-like aspect ratio (tall and narrow) or (wide for landscape)
                            if (1.5 < aspect_ratio < 3.0 or 0.3 < aspect_ratio < 0.7) and is_in_shoulder_area:
                                is_phone = True
                                phone_type = f"Possible Phone ({class_name})"
                                detection_threshold = SHOULDER_PHONE_THRESH  # Lower threshold for indirect detection
                        
                        # Strategy 3: Small rectangular objects near shoulders/sides
                        elif obj_area > PHONE_SIZE_THRESH * PHONE_SIZE_THRESH and obj_area < 5000:  # Not too large
                            is_in_shoulder_area = (center_x < frame_w * 0.3 or center_x > frame_w * 0.7) and center_y < frame_h * 0.8
                            aspect_ratio = obj_height / max(obj_width, 1)
                            
                            if (1.2 < aspect_ratio < 4.0) and is_in_shoulder_area:
                                is_phone = True
                                phone_type = f"Shoulder Object ({class_name})"
                                detection_threshold = SHOULDER_PHONE_THRESH * 0.8  # Even lower threshold
                        
                        # If phone detected with sufficient confidence
                        if is_phone and conf > detection_threshold:
                            detections['phone'] = True
                            detections['confidence'] = max(detections['confidence'], conf)
                            
                            # Determine phone position
                            if center_x < frame_w * 0.3:
                                detections['phone_position'] = 'left_shoulder'
                            elif center_x > frame_w * 0.7:
                                detections['phone_position'] = 'right_shoulder'
                            elif center_y > frame_h * 0.6:
                                detections['phone_position'] = 'lap'
                            else:
                                detections['phone_position'] = 'center'
                            
                            # Enhanced visual feedback with position info
                            color = (0, 0, 255) if conf > PHONE_CONFIDENCE_THRESH else (0, 165, 255)
                            thickness = 3 if conf > PHONE_CONFIDENCE_THRESH else 2
                            
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                            cv2.putText(frame, f'📱 {phone_type}', (x1, y1-30),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            cv2.putText(frame, f'Conf: {conf:.2f} | Pos: {detections["phone_position"]}', (x1, y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
                        # Detect other potentially distracting objects with enhanced detection
                        elif class_name.lower() in ['laptop', 'book', 'cup', 'bottle', 'remote', 'mouse', 'keyboard'] and conf > 0.3:
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
                            cv2.putText(frame, f'{class_name}: {conf:.2f}', (x1, y1-10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
            
        except Exception as e:
            print(f"YOLO detection error: {e}")
            # Don't disable YOLO completely, just skip this frame
        
        return detections
    
    def run(self):
        """Main execution loop"""
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Cannot access camera")
            return
        
        # Set camera properties for FULL SCREEN display
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # Higher resolution for full screen
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)   # HD resolution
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
            
            print("🚗 Advanced Driver Safety System Started Successfully!")
            print("📋 Features Active:")
            print("  • STRICT Eye Closure Detection (FULLY closed eyes only)")
            print("  • COMPLETE YAWN CYCLE Detection (Full yawn: open→peak→close)")
            print("  • Enhanced Phone Detection (Shoulder-held, Low confidence)")
            print("  • Head Turn Monitoring (5s alert)")
            print("  • Head Down Detection (6s alert)")
            print("  • IMMEDIATE No Face Detection (0.17s alarm)")
            if self.yolo_available:
                print("  • ✅ YOLOv8 Object Detection (Phones, Distracting Objects)")
                print(f"  • 🖥️ Running on: {self.yolo_model.device}")
            else:
                print("  • ❌ YOLO Disabled (Basic detection only)")
            print("🎮 Controls: Press 'H' for help, 'A' to toggle alarm, 'Q' to quit")
            print("📍 Please look straight ahead for calibration...")
            print("⏰ COMPLETE YAWN CYCLE DETECTION:")
            print("🔴 Eyes: SEVERE < 0.25 | 🟠 MODERATE < 0.20 | 🟡 LIGHT < 0.15")
            print("🥱 Full Yawn: Peak MAR >0.7 → Sustain >0.6 → Close <0.3 (Complete cycle)")
            print("💬 Normal Talking: MAR 0.25-0.6 (Completely ignored)")
            print("🚨 NO FACE ALARM: Triggers immediately after 0.17 seconds")
            print("🖥️ FULL SCREEN MODE: Press 'F' to toggle, 'ESC' to exit")
            print("-" * 60)
            
            # Full screen setup flag
            fullscreen_set = False
            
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
                    
                    # Calculate EAR for both eyes - Enhanced approach from test file
                    left_ear = self.calculate_ear(face_landmarks.landmark, self.LEFT_EYE)
                    right_ear = self.calculate_ear(face_landmarks.landmark, self.RIGHT_EYE)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    # Add to history for smoothing (same as test file)
                    self.ear_history.append(avg_ear)
                    smooth_ear = np.mean(self.ear_history)
                    
                    # Debug output for EAR values - less frequent to reduce clutter
                    if len(self.ear_history) % 60 == 0:  # Print every 2 seconds instead of every second
                        print(f"DEBUG: EAR={avg_ear:.3f}, Smooth={smooth_ear:.3f}, Counter={self.eye_closed_counter}")
                    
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
                    
                    # ═══════════════════════════════════════════════════════════════
                    # REMOVED OLD UI ELEMENTS - NOW USING DASHBOARD ONLY
                    # All metrics now displayed in the professional dashboard panels
                    # ═══════════════════════════════════════════════════════════════
                    
                    # Clean drowsiness detection display - ONLY show when detected
                    drowsiness_level = "AWAKE"
                    threshold_frames = 0
                    
                    # Determine drowsiness level based on smooth EAR value (STRICTER thresholds)
                    if smooth_ear < EYE_AR_SEVERE_THRESH:  # FULLY closed eyes (sleeping)
                        self.eye_closed_counter += 2  # Faster increment for severe cases
                        drowsiness_level = "SEVERE"
                        threshold_frames = SEVERE_FRAMES
                        # CLEAN display - centered, no clutter
                        cv2.putText(frame, f"EYES FULLY CLOSED: {self.eye_closed_counter}/{threshold_frames}", (50, 120), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    elif smooth_ear < EYE_AR_MODERATE_THRESH:  # Very drowsy
                        self.eye_closed_counter += 1
                        drowsiness_level = "MODERATE"
                        threshold_frames = MODERATE_FRAMES
                        cv2.putText(frame, f"VERY DROWSY: {self.eye_closed_counter}/{threshold_frames}", (50, 120), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    elif smooth_ear < EYE_AR_LIGHT_THRESH:  # Extremely drowsy
                        self.eye_closed_counter += 1
                        drowsiness_level = "LIGHT"
                        threshold_frames = LIGHT_FRAMES
                        cv2.putText(frame, f"EXTREMELY DROWSY: {self.eye_closed_counter}/{threshold_frames}", (50, 120), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    else:
                        # Eyes are open - reset counter gradually
                        if self.eye_closed_counter > 0:
                            self.eye_closed_counter = max(0, self.eye_closed_counter - 3)  # Faster reset
                        # Show AWAKE status cleanly
                        cv2.putText(frame, f"EYES OPEN (Counter: {self.eye_closed_counter})", (50, 120), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # Clean alert system - organized vertically, no overlap
                    alert_triggered = False
                    
                    if drowsiness_level == "SEVERE" and self.eye_closed_counter >= SEVERE_FRAMES:
                        alert_triggered = True
                        drowsy = True
                        # MAIN ALERT - centered in video area (avoiding UI panels)
                        alert_center_x = 350
                        alert_y = 300  # Below top panel (140px)
                        cv2.putText(frame, "DRIVER SLEEPING!", (alert_center_x, alert_y), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
                        cv2.putText(frame, "WAKE UP NOW!", (alert_center_x + 50, alert_y + 50), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                        self.play_alarm("drowsiness")
                        self.log_event("severe_drowsiness", "CRITICAL", f"EAR={smooth_ear:.3f}, level=SEVERE, frames={self.eye_closed_counter}")
                        self.stats['drowsy_count'] += 1  # Increment drowsy counter
                        print(f"⚠️  SLEEPING DETECTED! EAR={smooth_ear:.3f}, Frames={self.eye_closed_counter}")
                        
                    elif drowsiness_level == "MODERATE" and self.eye_closed_counter >= MODERATE_FRAMES:
                        alert_triggered = True
                        drowsy = True
                        alert_center_x = 350
                        alert_y = 300
                        cv2.putText(frame, "DROWSINESS ALERT!", (alert_center_x, alert_y), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 165, 255), 2)
                        cv2.putText(frame, "Stay Alert!", (alert_center_x + 70, alert_y + 40), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                        self.play_alarm("drowsiness")
                        self.log_event("moderate_drowsiness", "HIGH", f"EAR={smooth_ear:.3f}, level=MODERATE, frames={self.eye_closed_counter}")
                        self.stats['drowsy_count'] += 1  # Increment drowsy counter
                        print(f"⚠️  MODERATE DROWSINESS! EAR={smooth_ear:.3f}, Frames={self.eye_closed_counter}")
                        
                    elif drowsiness_level == "LIGHT" and self.eye_closed_counter >= LIGHT_FRAMES:
                        alert_triggered = True
                        alert_center_x = 370
                        alert_y = 300
                        cv2.putText(frame, "Take a Break", (alert_center_x, alert_y), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                        self.log_event("light_drowsiness", "MEDIUM", f"EAR={smooth_ear:.3f}, level=LIGHT, frames={self.eye_closed_counter}")
                        self.stats['drowsy_count'] += 1  # Increment drowsy counter
                        print(f"💤 LIGHT DROWSINESS! EAR={smooth_ear:.3f}, Frames={self.eye_closed_counter}")
                    
                    # Complete yawn cycle detection - only triggers for full yawns
                    if mar > YAWN_INTENSITY_THRESH:  # Peak yawn intensity (MAR > 0.7)
                        # Very high intensity - potential yawn peak
                        if not self.yawn_cycle_started:
                            self.yawn_cycle_started = True
                            self.max_yawn_intensity = mar
                        
                        self.yawn_peak_reached = True
                        self.max_yawn_intensity = max(self.max_yawn_intensity, mar)
                        self.sustained_mouth_open += 1
                        self.talking_counter = 0
                        
                    elif mar > MOUTH_AR_THRESH and self.yawn_cycle_started:  # Sustained yawn (MAR > 0.6)
                        # Medium-high opening during yawn cycle
                        self.sustained_mouth_open += 1
                        self.talking_counter = 0
                        
                    elif mar < YAWN_COMPLETION_THRESH and self.yawn_cycle_started and self.yawn_peak_reached:
                        # Mouth closing after yawn - check for completion
                        self.yawn_completion_counter += 1
                        
                        # Check if complete yawn cycle is detected
                        if (self.yawn_completion_counter >= 10 and  # Mouth closed for 10 frames
                            self.sustained_mouth_open >= YAWN_DURATION_THRESH and  # Sustained for 1+ seconds
                            self.max_yawn_intensity > YAWN_INTENSITY_THRESH):  # Reached peak intensity
                            
                            # COMPLETE YAWN DETECTED!
                            yawn_duration_sec = self.sustained_mouth_open / 30.0
                            
                            # Position yawn alerts in center video area (avoiding panels)
                            yawn_x = 320
                            yawn_y = 280
                            cv2.putText(frame, "🥱 COMPLETE YAWN DETECTED!", (yawn_x, yawn_y), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
                            cv2.putText(frame, f"FULL YAWN CYCLE COMPLETED!", (yawn_x, yawn_y + 30), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 100, 255), 2)
                            cv2.putText(frame, f"Peak: {self.max_yawn_intensity:.3f} | Duration: {yawn_duration_sec:.1f}s", (yawn_x, yawn_y + 60), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                            cv2.putText(frame, "FATIGUE WARNING!", (yawn_x, yawn_y + 90), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                            
                            self.play_alarm("general")
                            self.log_event("complete_yawn_cycle", "HIGH", 
                                         f"peak_MAR={self.max_yawn_intensity:.3f}, duration={yawn_duration_sec:.1f}s")
                            self.stats['yawn_count'] += 1  # Increment yawn counter
                            self.stats['yawn_count'] += 1  # Increment yawn counter
                            
                            # Reset all yawn tracking variables
                            self.yawn_cycle_started = False
                            self.yawn_peak_reached = False
                            self.max_yawn_intensity = 0.0
                            self.yawn_completion_counter = 0
                            self.sustained_mouth_open = 0
                            self.mouth_open_counter = 0
                        
                    elif mar > TALKING_THRESH:  # Normal talking range (MAR 0.25-0.6)
                        # Normal talking - reset yawn detection if not in cycle
                        self.talking_counter += 1
                        
                        if not self.yawn_cycle_started:
                            # Not in yawn cycle, just normal talking
                            cv2.putText(frame, f"Normal Talking: {mar:.3f}", (350, 50), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                            # Reset any accidental counters
                            self.sustained_mouth_open = 0
                            self.mouth_open_counter = 0
                        
                    else:  # Mouth mostly closed (MAR < 0.25)
                        # Mouth closed - continue yawn completion check if in cycle
                        if self.yawn_cycle_started and self.yawn_peak_reached:
                            self.yawn_completion_counter += 1
                        else:
                            # Not in yawn cycle, reset everything
                            self.yawn_cycle_started = False
                            self.yawn_peak_reached = False
                            self.max_yawn_intensity = 0.0
                            self.yawn_completion_counter = 0
                            self.sustained_mouth_open = 0
                            self.mouth_open_counter = 0
                            self.talking_counter = max(0, self.talking_counter - 1)
                    
                    # Timeout for incomplete yawn cycles (prevent getting stuck)
                    if self.yawn_cycle_started and self.sustained_mouth_open > 90:  # 3 seconds timeout
                        cv2.putText(frame, "Incomplete yawn - resetting", (350, 100), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                        # Reset everything
                        self.yawn_cycle_started = False
                        self.yawn_peak_reached = False
                        self.max_yawn_intensity = 0.0
                        self.yawn_completion_counter = 0
                        self.sustained_mouth_open = 0
                        self.mouth_open_counter = 0
                    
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
                                # Position head down alerts in center video area
                                head_x = 340
                                head_y = 320
                                cv2.putText(frame, "HEAD DOWN ALERT!", (head_x, head_y), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                                cv2.putText(frame, "LOOK AT ROAD!", (head_x + 30, head_y + 30), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                                self.play_alarm("distraction")
                                self.log_event("head_down", "HIGH", 
                                             f"pitch={relative_pitch:.1f}, duration={self.head_down_counter}")
                                self.stats['distraction_count'] += 1  # Increment distraction counter
                        
                        elif significant_turn:
                            # Head turn detection (left/right)
                            self.looking_straight_counter = 0
                            self.head_turn_counter += 1
                            self.head_down_counter = 0
                            
                            # Brief glance (acceptable for mirror checking)
                            if self.head_turn_counter < BRIEF_GLANCE_FRAMES:
                                self.is_brief_glance = True
                                # Mirror check note removed to declutter
                            
                            # Sustained turn (concerning)
                            elif self.head_turn_counter >= HEAD_TURN_ALERT_FRAMES:
                                self.is_sustained_turn = True
                                distracted = True
                                # Position head turn alerts in center video area
                                turn_x = 330
                                turn_y = 360
                                cv2.putText(frame, "HEAD TURN ALERT!", (turn_x, turn_y), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
                                cv2.putText(frame, "LOOK FORWARD!", (turn_x + 30, turn_y + 30), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                                self.play_alarm("distraction")
                                self.log_event("head_turn", "HIGH", 
                                             f"rel_yaw={relative_yaw:.1f}, duration={self.head_turn_counter}")
                                self.stats['distraction_count'] += 1  # Increment distraction counter
                        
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
                
                # IMMEDIATE alarm for no face detection
                if not face_results.multi_face_landmarks:  # No face detected
                    self.face_detected_recently = False
                    self.no_face_counter += 1
                    
                    # Position no-face alerts in center video area
                    noface_x = 300
                    noface_y = 250
                    cv2.putText(frame, "NO FACE DETECTED!", (noface_x, noface_y), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.putText(frame, "Position yourself in camera view", (noface_x - 50, noface_y + 40), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # IMMEDIATE alarm when no face is detected (every 1 second)
                    if self.no_face_counter >= NO_FACE_ALERT_FRAMES:
                        cv2.putText(frame, "DRIVER NOT DETECTED!", (noface_x - 30, noface_y + 80), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                        self.play_alarm("no_face")
                        self.log_event("no_face", "HIGH", f"no_face_duration={self.no_face_counter}")
                        self.stats['no_face_count'] += 1  # Increment no face counter
                        
                        # Reset counter to continue alarming every 1 second
                        self.no_face_counter = NO_FACE_ALERT_FRAMES - 10  # Continue alarming
                    
                    # EMERGENCY alarm for extended no face detection
                    elif self.no_face_counter > 5:  # After just 5 frames (~0.17 seconds)
                        cv2.putText(frame, "⚠️ POSITION FACE IN VIEW! ⚠️", (noface_x - 100, noface_y + 120), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                        # Play immediate alarm
                        self.play_alarm("no_face")
                    
                    # Reset all other counters when no face is detected
                    self.eye_closed_counter = 0
                    self.mouth_open_counter = 0
                    self.talking_counter = 0
                    self.sustained_mouth_open = 0
                    # Reset yawn cycle variables
                    self.yawn_peak_reached = False
                    self.yawn_cycle_started = False
                    self.max_yawn_intensity = 0.0
                    self.yawn_completion_counter = 0
                    self.head_turn_counter = 0
                    self.head_down_counter = 0
                    self.ear_history.clear()  # Clear EAR history like in test file
                    
                    # Set status variables
                    drowsy = False
                    distracted = False
                
                # Debug: Remove debug text to declutter display
                # Object detection information removed to keep UI clean
                
                if yolo_detections['phone']:
                    phone_pos = yolo_detections['phone_position']
                    confidence = yolo_detections['confidence']
                    
                    # Position phone alerts in center video area (avoiding panels)
                    phone_x = 320
                    phone_y = 240
                    
                    # Main phone alert
                    cv2.putText(frame, "PHONE DETECTED!", (phone_x, phone_y), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
                    cv2.putText(frame, "PUT PHONE AWAY!", (phone_x + 20, phone_y + 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
                    
                    # Position-specific alerts
                    if phone_pos == 'left_shoulder':
                        cv2.putText(frame, "Phone at LEFT SHOULDER", (phone_x, phone_y + 60), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                    elif phone_pos == 'right_shoulder':
                        cv2.putText(frame, "Phone at RIGHT SHOULDER", (phone_x, phone_y + 60), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                    elif phone_pos == 'lap':
                        cv2.putText(frame, "Phone in LAP area", (phone_x, phone_y + 60), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                    else:
                        cv2.putText(frame, "Phone in VIEW", (phone_x, phone_y + 60), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 100, 0), 2)
                    
                    cv2.putText(frame, f"Detection confidence: {confidence:.2f}", (phone_x, phone_y + 90), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 150, 0), 2)
                    
                    self.play_alarm("distraction")
                    self.log_event("phone_usage", "HIGH", 
                                 f"confidence={confidence:.2f}, position={phone_pos}")
                    self.stats['distraction_count'] += 1  # Increment distraction counter
                    self.stats['phone_detected_count'] += 1  # Increment phone counter
                
                # Status indicators removed - displayed in dashboard panels instead
                
                # Controls and alarm status removed - now in bottom dashboard panel
                
                # Old status display removed - now handled by professional dashboard UI
                
                # ═══════════════════════════════════════════════════════════════
                # UPDATE STATISTICS FOR UI DASHBOARD
                # ═══════════════════════════════════════════════════════════════
                
                # Calculate FPS
                current_time = time.time()
                if hasattr(self, 'last_frame_time'):
                    fps = 1.0 / (current_time - self.last_frame_time)
                    self.stats['fps'] = fps
                self.last_frame_time = current_time
                
                # Update session time
                session_duration = int(current_time - self.stats['session_start_time'])
                minutes = session_duration // 60
                seconds = session_duration % 60
                self.stats['session_time'] = f"{minutes:02d}:{seconds:02d}"
                
                # Update real-time metrics
                if face_results.multi_face_landmarks:
                    self.stats['ear'] = smooth_ear
                    self.stats['mar'] = mar
                    self.stats['head_yaw'] = yaw
                    self.stats['head_pitch'] = pitch
                    
                    # Update eye status
                    if smooth_ear < EYE_AR_SEVERE_THRESH:
                        self.stats['eye_status'] = 'CLOSED'
                        self.stats['eye_status_level'] = 'danger'
                    elif smooth_ear < EYE_AR_MODERATE_THRESH:
                        self.stats['eye_status'] = 'Drowsy'
                        self.stats['eye_status_level'] = 'warning'
                    else:
                        self.stats['eye_status'] = 'Open'
                        self.stats['eye_status_level'] = 'normal'
                    
                    # Update face status
                    self.stats['face_status'] = 'Detected'
                    self.stats['face_status_level'] = 'normal'
                    
                    # Update distraction status
                    if yolo_detections['phone']:
                        self.stats['distraction'] = 'Phone'
                        self.stats['distraction_level'] = 'danger'
                    elif abs(yaw) > HEAD_YAW_THRESH:
                        self.stats['distraction'] = 'Head Turn'
                        self.stats['distraction_level'] = 'warning'
                    else:
                        self.stats['distraction'] = 'None'
                        self.stats['distraction_level'] = 'normal'
                    
                    # Update yawn status
                    if self.yawn_cycle_started:
                        if self.yawn_peak_reached:
                            self.stats['yawn_status'] = 'Yawning'
                            self.stats['yawn_level'] = 'warning'
                        else:
                            self.stats['yawn_status'] = 'Starting'
                            self.stats['yawn_level'] = 'warning'
                    else:
                        self.stats['yawn_status'] = 'Normal'
                        self.stats['yawn_level'] = 'normal'
                else:
                    # No face detected
                    self.stats['face_status'] = 'Not Found'
                    self.stats['face_status_level'] = 'danger'
                
                # ═══════════════════════════════════════════════════════════════
                # RENDER PROFESSIONAL UI DASHBOARD
                # ═══════════════════════════════════════════════════════════════
                
                # Draw all UI components
                self.ui_dashboard.draw_top_dashboard(frame, self.stats)
                self.ui_dashboard.draw_side_panel(frame, self.stats)
                self.ui_dashboard.draw_bottom_controls(frame)
                
                # Display frame in FULL SCREEN
                cv2.imshow("Advanced Driver Safety System", frame)
                
                # Set full screen on first display
                if not fullscreen_set and self.fullscreen_enabled:
                    cv2.namedWindow("Advanced Driver Safety System", cv2.WINDOW_NORMAL)
                    cv2.setWindowProperty("Advanced Driver Safety System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    fullscreen_set = True
                    print("🖥️ FULL SCREEN MODE ACTIVATED - Press 'F' to toggle, 'ESC' to exit")
                
                # Enhanced keyboard controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or Esc
                    break
                elif key == ord('f') or key == ord('F'):  # Toggle full screen
                    self.fullscreen_enabled = not self.fullscreen_enabled
                    if self.fullscreen_enabled:
                        cv2.namedWindow("Advanced Driver Safety System", cv2.WINDOW_NORMAL)
                        cv2.setWindowProperty("Advanced Driver Safety System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                        print("🖥️ FULL SCREEN MODE ON")
                    else:
                        cv2.setWindowProperty("Advanced Driver Safety System", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow("Advanced Driver Safety System", 1280, 720)
                        print("🖥️ WINDOWED MODE ON")
                elif key == ord('a') or key == ord('A'):  # Toggle alarm
                    self.stats['alarm_enabled'] = not self.stats['alarm_enabled']
                    status = "ENABLED" if self.stats['alarm_enabled'] else "DISABLED"
                    print(f"🔊 ALARM {status}")
                    print(f"   Press 'A' again to toggle alarm {('OFF' if self.stats['alarm_enabled'] else 'ON')}")
                elif key == ord('c') or key == ord('C'):  # Toggle controls display
                    self.show_controls = not self.show_controls
                elif key == ord('r') or key == ord('R'):  # Reset calibration
                    self.calibrated = False
                    self.yaw_window.clear()
                    self.ear_history.clear()  # Also clear EAR history like test file
                    self.eye_closed_counter = 0  # Reset counter like test file
                    print("🔄 Calibration reset. Look straight ahead.")
                elif key == ord('y') or key == ord('Y'):  # Toggle YOLO
                    if self.yolo_model is not None:
                        self.yolo_available = not self.yolo_available
                        status = "ENABLED" if self.yolo_available else "DISABLED"
                        print(f"🔍 YOLO Object Detection {status}")
                elif key == ord('s') or key == ord('S'):  # Save current settings
                    print("💾 Settings saved (feature not implemented)")
                elif key == ord('h') or key == ord('H'):  # Show help
                    print("\n" + "="*50)
                    print("ADVANCED KEYBOARD CONTROLS:")
                    print("F - Toggle full screen / windowed mode")
                    print("A - Toggle alarm on/off")
                    print("C - Toggle controls display")
                    print("R - Reset calibration")
                    print("Y - Toggle YOLO object detection")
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
