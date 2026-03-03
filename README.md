# Advanced Driver Safety System

A comprehensive real-time driver safety monitoring system that uses computer vision and machine learning to detect drowsiness, distraction, and unsafe driving behaviors.

## Features

### 🚗 Core Safety Detection
- **Drowsiness Detection**: Real-time eye closure monitoring with EAR (Eye Aspect Ratio)
- **Yawning Detection**: Mouth aspect ratio analysis for fatigue detection
- **Head Pose Tracking**: Monitors head orientation for distraction detection
- **Phone Usage Detection**: YOLO-based object detection for mobile phone usage

### 🔧 Technical Features
- **Dual AI Approach**: Combines MediaPipe facial landmarks with YOLO object detection
- **Real-time Processing**: Optimized for live camera feed processing
- **Audio Alerts**: Immediate alarm system for safety violations
- **Data Logging**: Comprehensive CSV logging of all safety events
- **Visual Feedback**: Real-time status indicators and alerts

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam access
- Windows/Linux/macOS

### Setup Instructions

1. **Clone or create the project directory**:
   ```bash
   mkdir driver_safety_system
   cd driver_safety_system
   ```

2. **Create virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the system**:
   ```bash
   python main.py
   ```

## Configuration

### Threshold Tuning
You can adjust detection sensitivity by modifying these parameters in `main.py`:

```python
# Eye closure detection
EYE_AR_THRESH = 0.20      # Lower = more sensitive
EYE_AR_CONSEC_FRAMES = 20 # Frames before alert

# Yawning detection
MOUTH_AR_THRESH = 0.65    # Higher = less sensitive
MOUTH_AR_CONSEC = 15      # Frames before alert

# Head pose detection
HEAD_YAW_THRESH = 30.0    # Degrees (left/right)
HEAD_PITCH_THRESH = 25.0  # Degrees (up/down)

# Phone detection
PHONE_CONFIDENCE_THRESH = 0.5  # YOLO confidence threshold
```

## Usage

### Controls
- **'q'** or **ESC**: Quit the application
- Camera feed is automatically mirrored for natural interaction

### Real-time Indicators
- **Green Status**: Driver is alert and focused
- **Orange Status**: Distraction detected (head turned)
- **Red Status**: Drowsiness detected (eyes closed)

### Alerts
- **Eye Closure**: Triggered when eyes are closed for extended period
- **Yawning**: Detected through mouth aspect ratio analysis
- **Head Turn**: When driver looks away from the road
- **Phone Usage**: When mobile phone is detected in frame

## Data Logging

The system automatically logs all safety events to `driver_safety_log.csv` with:
- Timestamp
- Event type (drowsiness, yawning, head_turn, phone_usage)
- Severity level (LOW, MEDIUM, HIGH)
- Technical details (confidence scores, measurements)

## Technical Architecture

### AI Models Used
1. **MediaPipe Face Mesh**: 468 facial landmarks for precise eye/mouth tracking
2. **MediaPipe Hands**: Hand gesture and position detection
3. **YOLOv8**: Object detection for phone and other distracting items

### Processing Pipeline
1. **Camera Input**: Real-time video capture
2. **Face Detection**: MediaPipe face mesh processing
3. **Feature Extraction**: EAR, MAR, and head pose calculation
4. **Object Detection**: YOLO processing for phone detection
5. **Alert Generation**: Multi-threshold safety assessment
6. **Audio/Visual Feedback**: Real-time alerts and logging

## Performance Optimization

### System Requirements
- **CPU**: Intel i5 or equivalent (recommended)
- **RAM**: 4GB minimum, 8GB recommended
- **Camera**: USB webcam or built-in camera
- **OS**: Windows 10+, Ubuntu 18.04+, macOS 10.14+

### Performance Tips
- Close unnecessary applications while running
- Ensure good lighting for optimal face detection
- Position camera at eye level for accurate head pose estimation
- Use dedicated USB ports for camera connection

## Troubleshooting

### Common Issues

1. **Camera Access Error**:
   - Check camera permissions
   - Ensure no other applications are using the camera
   - Try different camera indices (0, 1, 2...)

2. **YOLO Model Loading Error**:
   - Check internet connection (first run downloads model)
   - Verify disk space for model files
   - Restart application

3. **False Positive Alerts**:
   - Adjust threshold values
   - Improve lighting conditions
   - Ensure proper camera positioning

4. **Audio Issues**:
   - Check system audio settings
   - Verify pygame audio initialization
   - Test with different audio backends

### Debug Mode
For debugging, you can add verbose output by modifying the YOLO detection:
```python
results = self.yolo_model(frame, verbose=True)
```

## Advanced Configuration

### Custom Alarm Sounds
Replace the auto-generated alarm by placing your own `alarm.wav` file in the project directory.

### Multiple Camera Support
Modify the camera initialization to use different cameras:
```python
cap = cv2.VideoCapture(1)  # Try 0, 1, 2... for different cameras
```

### Logging Customization
Modify the `log_event` method to change logging format or add new fields.

## Safety Considerations

⚠️ **Important Safety Notes**:
- This system is an aid, not a replacement for responsible driving
- Always maintain primary attention on the road
- System performance may vary with lighting and environmental conditions
- Regular system testing and calibration recommended

## Contributing

Feel free to contribute improvements:
1. Fork the repository
2. Create feature branch
3. Submit pull request with detailed description

## License

This project is for educational and research purposes. Use responsibly and in accordance with local laws and regulations regarding driver monitoring systems.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review configuration options
3. Test with different hardware setups
4. Consider environmental factors (lighting, positioning)

---

**Stay Safe, Drive Alert! 🚗💡**
