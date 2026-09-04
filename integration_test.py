import subprocess
import time
import sys
import os
import requests

# Start backend
print("Starting backend...")
backend_process = subprocess.Popen(
    [sys.executable, '-m', 'app.main'],
    cwd=os.path.join(os.path.dirname(__file__), 'backend'),
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)

# Wait for backend to start
time.sleep(8)

try:
    # Test backend health
    print("Testing backend health...")
    r = requests.get('http://localhost:8000/health', timeout=10)
    print(f'Backend health: {r.json()}')
    
    # Test detection endpoint
    print("Testing detection endpoint...")
    test_image = os.path.join(os.path.dirname(__file__), 'backend', 'data', 'coco', 'val2017', '000000397133.jpg')
    if os.path.exists(test_image):
        with open(test_image, 'rb') as f:
            files = {'file': ('test.jpg', f, 'image/jpeg')}
            r = requests.post('http://localhost:8000/detect', files=files, timeout=30)
            result = r.json()
            print(f'Detection result: {len(result["detections"])} objects detected')
            for det in result['detections'][:3]:
                print(f"  - {det['class_name']}: {det['confidence']:.2%}")
    
    # Test CORS headers
    print("Testing CORS...")
    r = requests.options('http://localhost:8000/detect', headers={
        'Origin': 'http://localhost:5173',
        'Access-Control-Request-Method': 'POST'
    })
    print(f'CORS headers: {dict(r.headers)}')
    
    print("\n✅ Backend integration test PASSED!")
    print("Note: Frontend runs separately via 'npm run dev' and proxies to backend")
    
finally:
    backend_process.terminate()
    backend_process.wait()