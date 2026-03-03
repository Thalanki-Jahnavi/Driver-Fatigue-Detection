#!/usr/bin/env python3
"""
Advanced Driver Safety System - Dependency Installer
This script ensures all required packages are properly installed
"""

import subprocess
import sys
import os

def install_package(package_name, pip_name=None):
    """Install a package using pip"""
    if pip_name is None:
        pip_name = package_name
    
    try:
        __import__(package_name)
        print(f"✅ {package_name} is already installed")
        return True
    except ImportError:
        print(f"🔄 Installing {package_name}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
            print(f"✅ {package_name} installed successfully")
            return True
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package_name}")
            return False

def check_and_install_dependencies():
    """Check and install all required dependencies"""
    print("🚗 Advanced Driver Safety System - Dependency Check")
    print("=" * 50)
    
    # List of required packages
    dependencies = [
        ("cv2", "opencv-python"),
        ("mediapipe", "mediapipe"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("pygame", "pygame"),
        ("torch", "torch"),
        ("ultralytics", "ultralytics"),
    ]
    
    failed_packages = []
    
    for package, pip_name in dependencies:
        if not install_package(package, pip_name):
            failed_packages.append(package)
    
    print("\n" + "=" * 50)
    
    if failed_packages:
        print(f"❌ Failed to install: {', '.join(failed_packages)}")
        print("Please install these manually:")
        for package in failed_packages:
            print(f"  pip install {package}")
        return False
    else:
        print("✅ All dependencies installed successfully!")
        print("\n🚀 You can now run: python main.py")
        return True

def test_imports():
    """Test if all imports work correctly"""
    print("\n🧪 Testing imports...")
    
    try:
        import cv2
        print(f"✅ OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print(f"✅ MediaPipe version: {mp.__version__}")
    except ImportError as e:
        print(f"❌ MediaPipe import failed: {e}")
        return False
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"🖥️ CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        from ultralytics import YOLO
        print("✅ YOLO import successful")
    except ImportError as e:
        print(f"❌ YOLO import failed: {e}")
        return False
    
    print("✅ All imports working correctly!")
    return True

def main():
    """Main function"""
    print("🔧 Starting dependency installation...")
    
    # Install dependencies
    if not check_and_install_dependencies():
        print("❌ Dependency installation failed!")
        return False
    
    # Test imports
    if not test_imports():
        print("❌ Import testing failed!")
        return False
    
    print("\n🎉 Setup completed successfully!")
    print("You can now run the Driver Safety System with:")
    print("  python main.py")
    
    return True

if __name__ == "__main__":
    main()
