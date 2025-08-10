# Install required packages
import subprocess
import sys

packages = [
    'torch',
    'transformers',
    'datasets',
    'accelerate',
    'tokenizers'
]

print("Installing required packages...")
for package in packages:
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
        print(f"✓ {package} installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install {package}: {e}")

print("\nPackage installation complete!")