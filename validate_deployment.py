"""
Deployment validation script.
Checks that all deployment configurations are correct without requiring Docker/Cloud access.
"""

import os
import json
import yaml

def check_backend_render_yaml():
    """Validate render.yaml for backend deployment."""
    path = 'backend/render.yaml'
    if not os.path.exists(path):
        return False, "render.yaml not found"
    
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    
    if not config or 'services' not in config:
        return False, "No services defined"
    
    service = config['services'][0]
    required = ['type', 'name', 'env', 'dockerfilePath', 'startCommand']
    for field in required:
        if field not in service:
            return False, f"Missing field: {field}"
    
    if service['env'] != 'docker':
        return False, "env must be 'docker'"
    
    if service['dockerfilePath'] != './Dockerfile':
        return False, "dockerfilePath must be './Dockerfile'"
    
    return True, "render.yaml valid"


def check_frontend_vercel_json():
    """Validate vercel.json for frontend deployment."""
    path = 'frontend/vercel.json'
    if not os.path.exists(path):
        return False, "vercel.json not found"
    
    with open(path, 'r') as f:
        config = json.load(f)
    
    required = ['buildCommand', 'outputDirectory', 'framework']
    for field in required:
        if field not in config:
            return False, f"Missing field: {field}"
    
    if config['framework'] != 'vite':
        return False, "framework must be 'vite'"
    
    return True, "vercel.json valid"


def check_dockerfile():
    """Validate Dockerfile."""
    path = 'backend/Dockerfile'
    if not os.path.exists(path):
        return False, "Dockerfile not found"
    
    with open(path, 'r') as f:
        content = f.read()
    
    required = ['FROM python:', 'WORKDIR', 'COPY requirements.txt', 'pip install', 'EXPOSE 8000', 'CMD']
    for req in required:
        if req not in content:
            return False, f"Missing in Dockerfile: {req}"
    
    return True, "Dockerfile valid"


def check_model_files():
    """Check that model files exist and are reasonable size."""
    model_dir = 'backend/model'
    required = ['saved_model.keras', 'label_map.json', 'model_info.json']
    
    for req in required:
        path = os.path.join(model_dir, req)
        if not os.path.exists(path):
            return False, f"Missing model file: {req}"
        
        size = os.path.getsize(path)
        if size == 0:
            return False, f"Empty model file: {req}"
    
    # Check model size (should be < 100MB for Render free tier)
    model_size = os.path.getsize(os.path.join(model_dir, 'saved_model.keras'))
    if model_size > 100 * 1024 * 1024:
        return False, f"Model too large: {model_size / 1024 / 1024:.1f}MB"
    
    return True, f"Model files valid (model: {model_size / 1024 / 1024:.1f}MB)"


def check_frontend_env():
    """Check frontend environment configuration."""
    # Check that VITE_API_URL is referenced in code
    app_path = 'frontend/src/App.jsx'
    if not os.path.exists(app_path):
        return False, "App.jsx not found"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    if 'VITE_API_URL' not in content:
        return False, "VITE_API_URL not used in App.jsx"
    
    return True, "Frontend env config valid"


def check_gitignore():
    """Check .gitignore excludes large files."""
    path = '.gitignore'
    if not os.path.exists(path):
        return False, ".gitignore not found"
    
    with open(path, 'r') as f:
        content = f.read()
    
    required_patterns = [
        'venv/', 'node_modules/', '*.keras', '*.h5', 'data/', 
        '*.zip', 'backend/model/*'
    ]
    
    missing = []
    for pattern in required_patterns:
        if pattern not in content:
            missing.append(pattern)
    
    if missing:
        return False, f"Missing patterns in .gitignore: {missing}"
    
    return True, ".gitignore valid"


def main():
    print("=" * 60)
    print("DEPLOYMENT VALIDATION")
    print("=" * 60)
    
    checks = [
        ("Backend render.yaml", check_backend_render_yaml),
        ("Frontend vercel.json", check_frontend_vercel_json),
        ("Backend Dockerfile", check_dockerfile),
        ("Model files", check_model_files),
        ("Frontend env config", check_frontend_env),
        (".gitignore", check_gitignore),
    ]
    
    all_passed = True
    for name, check_func in checks:
        try:
            passed, message = check_func()
            status = "[PASS]" if passed else "[FAIL]"
            print(f"{status} {name}: {message}")
            if not passed:
                all_passed = False
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("ALL CHECKS PASSED - Ready for deployment!")
    else:
        print("SOME CHECKS FAILED - Fix before deploying")
    print("=" * 60)
    
    return all_passed


if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)