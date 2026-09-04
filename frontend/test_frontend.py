import subprocess
import time
import sys
import os
import requests

# Start the frontend dev server
print("Starting frontend dev server...")
frontend_process = subprocess.Popen(
    ['npm', 'run', 'dev', '--', '--host', '0.0.0.0', '--port', '5173'],
    cwd=os.path.join(os.path.dirname(__file__), '..', 'frontend'),
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)

# Wait for server to start
time.sleep(8)

try:
    # Test if frontend is accessible
    print("Testing frontend...")
    r = requests.get('http://localhost:5173', timeout=10)
    print(f'Frontend status: {r.status_code}')
    print('Frontend is running!')
    
finally:
    frontend_process.terminate()
    frontend_process.wait()
    stdout, stderr = frontend_process.communicate()
    if stdout:
        print("STDOUT:", stdout.decode()[:500])
    if stderr:
        print("STDERR:", stderr.decode()[:500])