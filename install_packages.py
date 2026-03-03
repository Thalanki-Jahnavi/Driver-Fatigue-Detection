"""
Installation script for Advanced Driver Safety System
Run this script to install all required packages
"""

import subprocess
import sys
import os

def install_package(package):
    """Install a single package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package}: {e}")
        return False

def main():
    print("🚗 Advanced Driver Safety System - Package Installer")
    print("=" * 60)
    
    # Essential packages for the driver safety system
    packages = [
        "opencv-python",
        "mediapipe", 
        "numpy",
        "pandas",
        "pygame",
        "scipy",
        "ultralytics",
        "torch",
        "torchvision"
    ]
    
    print("Installing required packages...")
    print("-" * 40)
    
    failed_packages = []
    
    for package in packages:
        print(f"\nInstalling {package}...")
        if not install_package(package):
            failed_packages.append(package)
    
    print("\n" + "=" * 60)
    print("INSTALLATION SUMMARY")
    print("=" * 60)
    
    if not failed_packages:
        print("🎉 All packages installed successfully!")
        print("\nYou can now run the driver safety system:")
        print("python main.py")
        print("\nOr test the installation:")
        print("python test_installation.py")
    else:
        print(f"⚠️  {len(failed_packages)} packages failed to install:")
        for package in failed_packages:
            print(f"  - {package}")
        print("\nTry installing them manually:")
        for package in failed_packages:
            print(f"pip install {package}")
    
    print("\n💡 If you encounter issues:")
    print("1. Make sure you're in the correct virtual environment")
    print("2. Update pip: python -m pip install --upgrade pip")
    print("3. Check your internet connection")
    print("4. Try installing packages one by one")

if __name__ == "__main__":
    main()
