"""
Configuration and utilities for the Advanced Driver Safety System
"""

import json
import os

class SafetyConfig:
    """Configuration management for the safety system"""
    
    def __init__(self, config_file="safety_config.json"):
        self.config_file = config_file
        self.default_config = {
            "detection_thresholds": {
                "eye_aspect_ratio": 0.20,
                "eye_closed_frames": 20,
                "mouth_aspect_ratio": 0.65,
                "mouth_open_frames": 15,
                "head_yaw_threshold": 30.0,
                "head_pitch_threshold": 25.0,
                "phone_confidence": 0.5
            },
            "alert_settings": {
                "alarm_repeat_interval": 3.0,
                "visual_alert_duration": 2.0,
                "severity_levels": {
                    "low": {"color": [0, 255, 255], "priority": 1},
                    "medium": {"color": [0, 165, 255], "priority": 2},
                    "high": {"color": [0, 0, 255], "priority": 3}
                }
            },
            "camera_settings": {
                "width": 640,
                "height": 480,
                "fps": 30,
                "camera_index": 0
            },
            "logging": {
                "enable_csv": True,
                "enable_console": True,
                "log_level": "INFO",
                "csv_filename": "driver_safety_log.csv"
            }
        }
        self.load_config()
    
    def load_config(self):
        """Load configuration from file or create default"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    self.config = json.load(f)
            except Exception as e:
                print(f"Error loading config: {e}. Using defaults.")
                self.config = self.default_config
        else:
            self.config = self.default_config
            self.save_config()
    
    def save_config(self):
        """Save current configuration to file"""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.config, f, indent=4)
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def get(self, key_path, default=None):
        """Get configuration value using dot notation"""
        keys = key_path.split('.')
        value = self.config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key_path, value):
        """Set configuration value using dot notation"""
        keys = key_path.split('.')
        config = self.config
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        config[keys[-1]] = value
        self.save_config()

# Severity levels
class AlertSeverity:
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

# Event types
class EventTypes:
    DROWSINESS = "drowsiness"
    YAWNING = "yawning"
    HEAD_TURN = "head_turn"
    PHONE_USAGE = "phone_usage"
    HAND_NEAR_FACE = "hand_near_face"
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"
