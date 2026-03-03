"""
Utility functions for the Advanced Driver Safety System
"""

import numpy as np
import cv2
import math
from scipy.spatial import distance as dist
from scipy.io.wavfile import write

def generate_alarm_sound(filename="alarm.wav", duration=1.0, frequency=880, sample_rate=44100):
    """Generate a custom alarm sound"""
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Create a more complex alarm pattern
    base_wave = np.sin(2 * np.pi * frequency * t)
    
    # Add harmonics for richer sound
    harmonic1 = 0.3 * np.sin(2 * np.pi * frequency * 2 * t)
    harmonic2 = 0.2 * np.sin(2 * np.pi * frequency * 3 * t)
    
    # Add amplitude modulation for urgency
    modulation = np.sin(2 * np.pi * 8 * t)
    
    # Combine all components
    alarm_wave = (base_wave + harmonic1 + harmonic2) * (0.7 + 0.3 * modulation)
    
    # Apply envelope for smooth start/end
    envelope = np.ones_like(alarm_wave)
    fade_samples = int(0.05 * sample_rate)  # 50ms fade
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    
    alarm_wave *= envelope
    
    # Normalize and convert to 16-bit
    alarm_wave = alarm_wave / np.max(np.abs(alarm_wave))
    alarm_wave = (alarm_wave * 32767 * 0.8).astype(np.int16)
    
    write(filename, sample_rate, alarm_wave)
    return filename

def calculate_eye_aspect_ratio(landmarks, eye_indices):
    """Calculate Eye Aspect Ratio (EAR) for drowsiness detection"""
    # Vertical eye landmarks
    A = dist.euclidean(landmarks[eye_indices[1]], landmarks[eye_indices[5]])
    B = dist.euclidean(landmarks[eye_indices[2]], landmarks[eye_indices[4]])
    
    # Horizontal eye landmark
    C = dist.euclidean(landmarks[eye_indices[0]], landmarks[eye_indices[3]])
    
    # Compute the eye aspect ratio
    if C > 0:
        ear = (A + B) / (2.0 * C)
    else:
        ear = 0.0
    
    return ear

def calculate_mouth_aspect_ratio(landmarks, mouth_indices):
    """Calculate Mouth Aspect Ratio (MAR) for yawning detection"""
    # Vertical mouth landmarks
    A = dist.euclidean(landmarks[mouth_indices[0]], landmarks[mouth_indices[1]])
    
    # Horizontal mouth landmarks
    B = dist.euclidean(landmarks[mouth_indices[2]], landmarks[mouth_indices[3]])
    
    # Compute the mouth aspect ratio
    if B > 0:
        mar = A / B
    else:
        mar = 0.0
    
    return mar

def draw_landmarks(image, landmarks, connections=None, color=(0, 255, 0), thickness=1):
    """Draw facial landmarks on image"""
    if landmarks is None:
        return image
    
    height, width = image.shape[:2]
    
    # Draw landmark points
    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(image, (x, y), 2, color, -1)
    
    # Draw connections if provided
    if connections:
        for connection in connections:
            start_idx, end_idx = connection
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start_point = landmarks[start_idx]
                end_point = landmarks[end_idx]
                
                start_x = int(start_point.x * width)
                start_y = int(start_point.y * height)
                end_x = int(end_point.x * width)
                end_y = int(end_point.y * height)
                
                cv2.line(image, (start_x, start_y), (end_x, end_y), color, thickness)
    
    return image

def calculate_head_pose_angles(landmarks, model_points, camera_matrix, dist_coeffs):
    """Calculate head pose angles (pitch, yaw, roll)"""
    try:
        # Solve PnP problem
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points, landmarks, camera_matrix, dist_coeffs
        )
        
        if not success:
            return 0, 0, 0
        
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
        print(f"Head pose calculation error: {e}")
        return 0, 0, 0

def smooth_signal(values, window_size=5):
    """Apply moving average smoothing to signal"""
    if len(values) < window_size:
        return np.mean(values) if values else 0
    
    return np.mean(values[-window_size:])

def create_status_overlay(frame, status, confidence=None, position=(10, 30)):
    """Create status overlay on frame"""
    x, y = position
    
    # Status color mapping
    colors = {
        'ALERT': (0, 255, 0),      # Green
        'DROWSY': (0, 0, 255),     # Red
        'DISTRACTED': (0, 165, 255), # Orange
        'WARNING': (0, 255, 255)    # Yellow
    }
    
    color = colors.get(status, (255, 255, 255))
    
    # Draw status text
    cv2.putText(frame, f"STATUS: {status}", (x, y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    # Draw confidence if provided
    if confidence is not None:
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (x, y + 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return frame

def create_alert_box(frame, message, alert_type="WARNING", position=None):
    """Create alert box overlay"""
    height, width = frame.shape[:2]
    
    if position is None:
        # Center the alert
        position = (width // 4, height // 3)
    
    x, y = position
    
    # Alert colors
    alert_colors = {
        'WARNING': (0, 255, 255),   # Yellow
        'DANGER': (0, 0, 255),      # Red
        'INFO': (255, 255, 0)       # Cyan
    }
    
    color = alert_colors.get(alert_type, (255, 255, 255))
    
    # Calculate text size
    (text_width, text_height), baseline = cv2.getTextSize(
        message, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
    )
    
    # Draw background rectangle
    padding = 10
    cv2.rectangle(frame, 
                  (x - padding, y - text_height - padding),
                  (x + text_width + padding, y + baseline + padding),
                  (0, 0, 0), -1)
    
    # Draw border
    cv2.rectangle(frame, 
                  (x - padding, y - text_height - padding),
                  (x + text_width + padding, y + baseline + padding),
                  color, 2)
    
    # Draw text
    cv2.putText(frame, message, (x, y), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    
    return frame

def validate_camera_access(camera_index=0):
    """Validate camera access and return camera info"""
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        return False, None
    
    # Get camera properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    cap.release()
    
    camera_info = {
        'index': camera_index,
        'width': width,
        'height': height,
        'fps': fps
    }
    
    return True, camera_info

def format_duration(seconds):
    """Format duration in seconds to human-readable format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"

class PerformanceMonitor:
    """Monitor system performance metrics"""
    
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.frame_times = []
        self.start_time = None
    
    def start_frame(self):
        """Mark the start of frame processing"""
        self.start_time = cv2.getTickCount()
    
    def end_frame(self):
        """Mark the end of frame processing and calculate FPS"""
        if self.start_time is None:
            return 0
        
        end_time = cv2.getTickCount()
        frame_time = (end_time - self.start_time) / cv2.getTickFrequency()
        
        self.frame_times.append(frame_time)
        if len(self.frame_times) > self.window_size:
            self.frame_times.pop(0)
        
        return self.get_fps()
    
    def get_fps(self):
        """Get current FPS"""
        if not self.frame_times:
            return 0
        
        avg_frame_time = np.mean(self.frame_times)
        return 1.0 / avg_frame_time if avg_frame_time > 0 else 0
    
    def get_avg_frame_time(self):
        """Get average frame processing time in milliseconds"""
        if not self.frame_times:
            return 0
        
        return np.mean(self.frame_times) * 1000  # Convert to milliseconds
