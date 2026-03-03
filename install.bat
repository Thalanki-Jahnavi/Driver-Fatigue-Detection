@echo off
echo Installing Advanced Driver Safety System packages...
echo.

REM Install core packages
pip install opencv-python
pip install mediapipe
pip install numpy
pip install pandas
pip install pygame
pip install scipy
pip install ultralytics
pip install torch torchvision

echo.
echo Installation complete!
echo You can now run: python main.py
pause
