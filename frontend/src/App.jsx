// Modern, attractive React frontend for object detection.
// Features: drag-drop, camera input, real-time preview, confidence sliders, detection details panel.

import React, { useState, useCallback, useRef, useEffect } from 'react';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

function App() {
  const [imageFile, setImageFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [detections, setDetections] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [imageDimensions, setImageDimensions] = useState({ width: 0, height: 0 });
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.3);
  const [showDetails, setShowDetails] = useState(false);
  const [selectedDetection, setSelectedDetection] = useState(null);
  const [cameraStream, setCameraStream] = useState(null);
  const [useCamera, setUseCamera] = useState(false);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const fileInputRef = useRef(null);

  // Class colors for consistent visualization
  const classColors = {
    person: '#e74c3c',
    bicycle: '#3498db',
    car: '#2ecc71',
    'traffic light': '#f39c12',
    dog: '#9b59b6'
  };

  const handleFileSelect = useCallback((file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please select an image file');
      return;
    }
    setError(null);
    setImageFile(file);
    setDetections([]);
    setSelectedDetection(null);
    
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    
    const img = new Image();
    img.onload = () => setImageDimensions({ width: img.width, height: img.height });
    img.src = url;
  }, []);

  const handleDragOver = (e) => { e.preventDefault(); e.currentTarget.classList.add('dragover'); };
  const handleDragLeave = (e) => { e.currentTarget.classList.remove('dragover'); };
  
  const handleDrop = (e) => {
    e.preventDefault();
    e.currentTarget.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) handleFileSelect(e.dataTransfer.files[0]);
  };

  const handleInputChange = (e) => {
    if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
  };

  const handleDetect = async () => {
    if (!imageFile) return;
    setLoading(true);
    setError(null);
    
    try {
      const formData = new FormData();
      formData.append('file', imageFile);
      formData.append('confidence_threshold', confidenceThreshold.toString());
      
      const response = await fetch(`${API_URL}/detect`, {
        method: 'POST',
        body: formData,
      });
      
      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || 'Detection failed');
      }
      
      const data = await response.json();
      setDetections(data.detections || []);
      setImageDimensions({ width: data.image_width, height: data.image_height });
      
    } catch (err) {
      setError(err.message);
      setDetections([]);
    } finally {
      setLoading(false);
    }
  };

  // Camera functions
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } } 
      });
      setCameraStream(stream);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setUseCamera(true);
      setImageFile(null);
      setPreviewUrl(null);
      setDetections([]);
    } catch (err) {
      setError('Camera access denied: ' + err.message);
    }
  };

  const stopCamera = () => {
    if (cameraStream) {
      cameraStream.getTracks().forEach(track => track.stop());
      setCameraStream(null);
    }
    setUseCamera(false);
  };

  const capturePhoto = () => {
    if (!videoRef.current || !canvasRef.current) return;
    
    const video = videoRef.current;
    const canvas = canvasRef.current;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);
    
    canvas.toBlob((blob) => {
      const file = new File([blob], 'camera_capture.jpg', { type: 'image/jpeg' });
      handleFileSelect(file);
      stopCamera();
    }, 'image/jpeg', 0.9);
  };

  const drawBoxesOnCanvas = useCallback(() => {
    if (!previewUrl || !videoRef.current || detections.length === 0) return null;
    
    const canvas = document.createElement('canvas');
    const source = useCamera ? videoRef.current : new Image();
    
    if (!useCamera) {
      source.src = previewUrl;
    }
    
    canvas.width = source.width || source.videoWidth || imageDimensions.width;
    canvas.height = source.height || source.videoHeight || imageDimensions.height;
    
    const ctx = canvas.getContext('2d');
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    
    detections.forEach((det, idx) => {
      const [ymin, xmin, ymax, xmax] = det.bbox;
      const x = xmin * canvas.width;
      const y = ymin * canvas.height;
      const width = (xmax - xmin) * canvas.width;
      const height = (ymax - ymin) * canvas.height;
      
      const color = classColors[det.class_name] || '#27ae60';
      const isSelected = selectedDetection === idx;
      
      // Draw box
      ctx.strokeStyle = isSelected ? '#fff' : color;
      ctx.lineWidth = isSelected ? 4 : 3;
      ctx.setLineDash(isSelected ? [10, 5] : []);
      ctx.strokeRect(x, y, width, height);
      ctx.setLineDash([]);
      
      // Draw label background
      const label = `${det.class_name} ${(det.confidence * 100).toFixed(1)}%`;
      ctx.font = 'bold 14px Inter, system-ui, sans-serif';
      const textWidth = ctx.measureText(label).width;
      const padding = 8;
      
      // Gradient background
      const gradient = ctx.createLinearGradient(x, y - 28, x, y);
      gradient.addColorStop(0, color);
      gradient.addColorStop(1, adjustColor(color, -30));
      
      ctx.fillStyle = gradient;
      ctx.fillRect(x, y - 28, textWidth + padding * 2, 28);
      
      // Draw label text
      ctx.fillStyle = '#fff';
      ctx.fillText(label, x + padding, y - 8);
      
      // Draw confidence bar
      const barWidth = width * det.confidence;
      ctx.fillStyle = 'rgba(255,255,255,0.3)';
      ctx.fillRect(x, y + height - 4, width, 4);
      ctx.fillStyle = color;
      ctx.fillRect(x, y + height - 4, barWidth, 4);
    });
    
    return canvas.toDataURL('image/jpeg', 0.95);
  }, [previewUrl, detections, selectedDetection, useCamera, imageDimensions]);

  // Helper to darken color
  const adjustColor = (color, amount) => {
    const hex = color.replace('#', '');
    const num = parseInt(hex, 16);
    const r = Math.max(0, Math.min(255, (num >> 16) + amount));
    const g = Math.max(0, Math.min(255, ((num >> 8) & 0x00FF) + amount));
    const b = Math.max(0, Math.min(255, (num & 0x0000FF) + amount));
    return `#${((1 << 24) + (r << 16) + (g << 8) + b).toString(16).slice(1)}`;
  };

  const annotatedImageUrl = drawBoxesOnCanvas();

  // Group detections by class for summary
  const detectionSummary = detections.reduce((acc, det) => {
    if (!acc[det.class_name]) acc[det.class_name] = { count: 0, maxConf: 0, color: classColors[det.class_name] };
    acc[det.class_name].count++;
    acc[det.class_name].maxConf = Math.max(acc[det.class_name].maxConf, det.confidence);
    return acc;
  }, {});

  const totalDetections = detections.length;

  return (
    <div className="app">
      <header className="header">
        <div className="header-content">
          <div className="logo">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <rect x="3" y="3" width="18" height="18" rx="2" />
              <circle cx="12" cy="12" r="3" />
              <path d="M12 15v3M12 6V3M15 12h3M6 12H3" />
            </svg>
            <span>Object Detection</span>
          </div>
          <div className="stats">
            {totalDetections > 0 && (
              <span className="badge">{totalDetections} object{totalDetections !== 1 ? 's' : ''} detected</span>
            )}
          </div>
        </div>
      </header>

      <main className="main">
        <div className="container">
          {/* Upload Area */}
          <section className="upload-section">
            <div
              className={`upload-area ${useCamera ? 'camera-mode' : ''}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => !useCamera && fileInputRef.current?.click()}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleInputChange}
                style={{ display: 'none' }}
              />
              
              {useCamera ? (
                <>
                  <video ref={videoRef} autoPlay playsInline muted />
                  <canvas ref={canvasRef} style={{ display: 'none' }} />
                  <div className="camera-controls">
                    <button className="btn btn-primary" onClick={capturePhoto} disabled={loading}>
                      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <circle cx="12" cy="12" r="10" />
                        <circle cx="12" cy="12" r="4" />
                      </svg>
                      Capture
                    </button>
                    <button className="btn btn-secondary" onClick={stopCamera}>
                      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <line x1="1" y1="1" x2="23" y2="23" />
                        <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
                      </svg>
                      Switch to Upload
                    </button>
                  </div>
                </>
              ) : (
                <>
                  <div className="upload-icon">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                      <polyline points="17 8 12 3 7 8" />
                      <line x1="12" y1="3" x2="12" y2="15" />
                    </svg>
                  </div>
                  <p className="upload-text">
                    {imageFile ? 'Click or drag to change image' : 'Drag & drop an image, or click to browse'}
                  </p>
                  <p className="upload-hint">
                    Supports: JPEG, PNG, WebP · Max: 10MB
                  </p>
                  <button className="btn btn-outline camera-btn" onClick={startCamera}>
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                      <circle cx="12" cy="12" r="4" />
                    </svg>
                    Use Camera
                  </button>
                </>
              )}
            </div>
          </section>

          {error && (
            <div className="error-toast" role="alert">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10" />
                <line x1="12" y1="8" x2="12" y2="12" />
                <line x1="12" y1="16" x2="12.01" y2="16" />
              </svg>
              <span>{error}</span>
              <button onClick={() => setError(null)} aria-label="Dismiss">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <line x1="18" y1="6" x2="6" y2="18" />
                  <line x1="6" y1="6" x2="18" y2="18" />
                </svg>
              </button>
            </div>
          )}

          {/* Confidence Threshold */}
          <div className="confidence-control">
            <label>
              <span>Confidence Threshold</span>
              <span className="threshold-value">{(confidenceThreshold * 100).toFixed(0)}%</span>
            </label>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
              disabled={loading}
            />
          </div>

          {/* Detect Button */}
          <button 
            className={`btn btn-primary btn-detect ${loading ? 'loading' : ''}`}
            onClick={handleDetect}
            disabled={!imageFile && !useCamera || loading}
          >
            {loading ? (
              <>
                <span className="spinner" />
                Analyzing...
              </>
            ) : (
              <>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="11" cy="11" r="8" />
                  <line x1="21" y1="21" x2="16.65" y2="16.65" />
                </svg>
                Detect Objects
              </>
            )}
          </button>

          {/* Results Preview */}
          {previewUrl && (
            <section className="preview-section">
              <div className="preview-wrapper">
                {annotatedImageUrl ? (
                  <img 
                    src={annotatedImageUrl} 
                    alt="Detection result" 
                    className="preview-image"
                    onClick={() => setShowDetails(true)}
                  />
                ) : (
                  <img 
                    src={previewUrl} 
                    alt="Preview" 
                    className="preview-image"
                    onClick={() => setShowDetails(true)}
                  />
                )}
              </div>
            </section>
          )}

          {/* Detection Summary Cards */}
          {totalDetections > 0 && (
            <section className="summary-section">
              <h3>Detection Summary</h3>
              <div className="summary-grid">
                {Object.entries(detectionSummary).map(([className, info]) => (
                  <div 
                    key={className} 
                    className="summary-card"
                    style={{ '--card-color': info.color }}
                    onClick={() => setSelectedDetection(
                      detections.findIndex(d => d.class_name === className)
                    )}
                  >
                    <div className="summary-icon" style={{ background: info.color }}>
                      <svg viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2">
                        {className === 'person' && (
                          <>
                            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
                            <circle cx="12" cy="7" r="4" />
                          </>
                        )}
                        {className === 'bicycle' && (
                          <>
                            <circle cx="12" cy="17" r="3" />
                            <circle cx="19" cy="17" r="3" />
                            <path d="M12 17V7h4v10" />
                            <path d="M12 7l-4 4" />
                          </>
                        )}
                        {className === 'car' && (
                          <>
                            <path d="M19 17h2c.6 0 1-.4 1-1v-3h-2v4H6v-4H4v3c0 .6.4 1 1 1h2" />
                            <circle cx="7" cy="17" r="2" />
                            <circle cx="17" cy="17" r="2" />
                          </>
                        )}
                        {className === 'traffic light' && (
                          <>
                            <rect x="7" y="3" width="10" height="18" rx="3" />
                            <circle cx="12" cy="8" r="2" />
                            <circle cx="12" cy="12" r="2" />
                            <circle cx="12" cy="16" r="2" />
                          </>
                        )}
                        {className === 'dog' && (
                          <>
                            <path d="M12 5c-3 0-5 2-5 4.5S9 14 12 14s5-2 5-4.5S15 5 12 5z" />
                            <path d="M12 9v4" />
                            <circle cx="10" cy="9" r="1" />
                            <circle cx="14" cy="9" r="1" />
                            <path d="M9 14h6" />
                          </>
                        )}
                      </svg>
                    </div>
                    <div className="summary-info">
                      <span className="summary-class">{className}</span>
                      <span className="summary-count">{info.count} detected</span>
                    </div>
                    <span className="summary-confidence">{(info.maxConf * 100).toFixed(0)}%</span>
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Detailed Detections List */}
          {totalDetections > 0 && (
            <section className="details-section">
              <div className="section-header">
                <h3>All Detections</h3>
                <button 
                  className="btn btn-ghost btn-sm"
                  onClick={() => setShowDetails(!showDetails)}
                >
                  {showDetails ? 'Hide Details' : 'Show Details'}
                </button>
              </div>
              
              {showDetails && (
                <div className="detections-list">
                  {detections.map((det, idx) => (
                    <div 
                      key={idx} 
                      className={`detection-item ${selectedDetection === idx ? 'selected' : ''}`}
                      onClick={() => setSelectedDetection(selectedDetection === idx ? null : idx)}
                      style={{ '--item-color': classColors[det.class_name] || '#27ae60' }}
                    >
                      <div className="detection-main">
                        <span className="detection-class-badge" style={{ background: classColors[det.class_name] || '#27ae60' }}>
                          {det.class_name}
                        </span>
                        <div className="detection-confidence-bar">
                          <div 
                            className="confidence-fill" 
                            style={{ width: `${det.confidence * 100}%`, background: classColors[det.class_name] || '#27ae60' }}
                          />
                        </div>
                        <span className="detection-confidence-value">
                          {(det.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      
                      {selectedDetection === idx && (
                        <div className="detection-expanded">
                          <div className="detail-row">
                            <span className="detail-label">Bounding Box</span>
                            <span className="detail-value bbox">
                              [{det.bbox.map(v => (v * 100).toFixed(1)).join('% , ')}%]
                            </span>
                          </div>
                          <div className="detail-row">
                            <span className="detail-label">Coordinates</span>
                            <span className="detail-value">
                              x: {(det.bbox[1] * imageDimensions.width).toFixed(0)} 
                              y: {(det.bbox[0] * imageDimensions.height).toFixed(0)} 
                              w: {((det.bbox[3] - det.bbox[1]) * imageDimensions.width).toFixed(0)} 
                              h: {((det.bbox[2] - det.bbox[0]) * imageDimensions.height).toFixed(0)}
                            </span>
                          </div>
                          <div className="detail-row">
                            <span className="detail-label">Class ID</span>
                            <span className="detail-value">{det.class_id}</span>
                          </div>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* Empty State */}
          {!imageFile && !useCamera && !loading && (
            <div className="empty-state">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1">
                <rect x="3" y="3" width="18" height="18" rx="2" />
                <circle cx="12" cy="12" r="3" />
                <path d="M12 15v3M12 6V3M15 12h3M6 12H3" />
              </svg>
              <h3>Ready to Detect</h3>
              <p>Upload an image or use your camera to detect objects</p>
              <div className="supported-classes">
                <span>Detects:</span>
                {CLASS_NAMES.map((c, i) => (
                  <span key={c} className="class-tag" style={{ background: classColors[c] + '20', color: classColors[c], borderColor: classColors[c] }}>
                    {c}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>

      <footer className="footer">
        <p>Powered by TensorFlow · SSD MobileNetV2 · <a href="https://github.com" target="_blank" rel="noopener">Open Source</a></p>
      </footer>
    </div>
  );
}

const CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog'];

export default App;