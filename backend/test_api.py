import requests
import time
import subprocess
import sys
import os

# Start the server
print("Starting server...")
server_process = subprocess.Popen([sys.executable, '-m', 'app.main'], 
                                   cwd=os.path.dirname(__file__))

# Wait for server to start
time.sleep(5)

try:
    # Test health endpoint
    print("Testing health endpoint...")
    r = requests.get('http://localhost:8000/health', timeout=10)
    print('Health:', r.json())
    
    # Test detect endpoint with a test image
    print("Testing detect endpoint...")
    # Use a test image from the dataset
    test_image_path = os.path.join(os.path.dirname(__file__), 'data', 'coco', 'val2017', '000000397133.jpg')
    if os.path.exists(test_image_path):
        with open(test_image_path, 'rb') as f:
            files = {'file': ('test.jpg', f, 'image/jpeg')}
            r = requests.post('http://localhost:8000/detect', files=files, timeout=30)
            print('Detect:', r.json())
    else:
        print("Test image not found")
    
finally:
    server_process.terminate()
    server_process.wait()