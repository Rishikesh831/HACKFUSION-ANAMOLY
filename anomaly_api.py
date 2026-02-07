"""
FastAPI Anomaly Detection Service
Real-time vital signs monitoring with intelligent alerts
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from collections import deque
import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import fft
import joblib
import os
import asyncio
import json

# ==================== CONFIGURATION ====================
WINDOW_SIZE = 60
STILLNESS_THRESHOLD = 0.1

# Alert thresholds for generating descriptive messages
THRESHOLDS = {
    'heart_rate': {'low': 50, 'high': 100, 'critical_low': 40, 'critical_high': 150},
    'temperature': {'low': 35.5, 'high': 38.0, 'critical_low': 35.0, 'critical_high': 39.5},
    'motion_stillness': {'high': 0.9}  # >90% stillness is concerning
}

# ==================== PYDANTIC MODELS ====================

class VitalReading(BaseModel):
    """Single vital sign reading from sensors"""
    timestamp: float = Field(..., description="Unix timestamp or monotonic counter")
    heart_rate: float = Field(..., ge=0, le=300, description="Heart rate in BPM")
    temperature: float = Field(..., ge=25, le=45, description="Body temperature in °C")
    x: float = Field(..., description="Accelerometer X axis")
    y: float = Field(..., description="Accelerometer Y axis")
    z: float = Field(..., description="Accelerometer Z axis")

class VitalsBatch(BaseModel):
    """Batch of vital readings for analysis"""
    readings: List[VitalReading] = Field(..., min_length=1)
    device_id: Optional[str] = Field(default="default", description="Device identifier")
    patient_id: Optional[str] = Field(default="unknown", description="Patient identifier")

class AlertResponse(BaseModel):
    """Alert response structure"""
    alert: bool
    severity: str  # "normal", "warning", "critical"
    message: str
    details: Dict[str, Any]
    timestamp: str
    anomaly_score: float
    recommendations: List[str]

class HealthStatus(BaseModel):
    """Overall health status"""
    status: str
    uptime: float
    total_predictions: int
    total_alerts: int
    model_loaded: bool

class StreamingReading(BaseModel):
    """Single reading for streaming endpoint"""
    device_id: str = "default"
    patient_id: str = "unknown"
    heart_rate: float
    temperature: float
    x: float
    y: float
    z: float

# ==================== FEATURE EXTRACTION ====================

def compute_slope(values):
    """Compute linear regression slope."""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values))
    slope, _ = np.polyfit(x, values, 1)
    return slope

def compute_motion_magnitude(x, y, z):
    """Compute motion magnitude."""
    return np.sqrt(x**2 + y**2 + z**2)

def compute_entropy(values, bins=10):
    """Compute Shannon entropy."""
    hist, _ = np.histogram(values, bins=bins, density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log2(hist + 1e-10))

def compute_zero_crossings(values):
    """Count zero crossings."""
    centered = values - np.mean(values)
    return np.sum(np.abs(np.diff(np.sign(centered))) > 0)

def compute_jerk(motion_mag):
    """Compute jerk (derivative of acceleration)."""
    jerk = np.diff(motion_mag)
    return np.mean(np.abs(jerk)) if len(jerk) > 0 else 0

def compute_spectral_energy(values):
    """Compute spectral energy using FFT."""
    if len(values) < 2:
        return 0.0
    fft_vals = np.abs(fft(values - np.mean(values)))
    return np.sum(fft_vals[:len(fft_vals)//2]**2) / len(values)

def extract_features(readings: List[VitalReading]) -> np.ndarray:
    """Extract all 30 features from readings."""
    hr = np.array([r.heart_rate for r in readings])
    temp = np.array([r.temperature for r in readings])
    x = np.array([r.x for r in readings])
    y = np.array([r.y for r in readings])
    z = np.array([r.z for r in readings])
    
    motion_mag = compute_motion_magnitude(x, y, z)
    
    features = {}
    
    # Heart Rate Features (10)
    features['hr_mean'] = np.mean(hr)
    features['hr_std'] = np.std(hr)
    features['hr_slope'] = compute_slope(hr)
    features['hr_min'] = np.min(hr)
    features['hr_max'] = np.max(hr)
    features['hr_range'] = np.max(hr) - np.min(hr)
    features['hr_skewness'] = stats.skew(hr) if len(hr) > 2 else 0
    features['hr_kurtosis'] = stats.kurtosis(hr) if len(hr) > 3 else 0
    features['hr_entropy'] = compute_entropy(hr)
    features['hr_zero_crossings'] = compute_zero_crossings(hr)
    
    # Temperature Features (6)
    features['temp_mean'] = np.mean(temp)
    features['temp_std'] = np.std(temp)
    features['temp_slope'] = compute_slope(temp)
    features['temp_min'] = np.min(temp)
    features['temp_max'] = np.max(temp)
    features['temp_range'] = np.max(temp) - np.min(temp)
    
    # Motion Features (6)
    features['motion_energy_mean'] = np.mean(motion_mag)
    features['motion_energy_std'] = np.std(motion_mag)
    features['motion_energy_max'] = np.max(motion_mag)
    features['motion_stillness'] = np.sum(motion_mag < STILLNESS_THRESHOLD) / len(motion_mag)
    features['motion_jerk_mean'] = compute_jerk(motion_mag)
    features['motion_jerk_max'] = np.max(np.abs(np.diff(motion_mag))) if len(motion_mag) > 1 else 0
    
    # Cross-modal Correlations (3)
    hr_temp_corr = np.corrcoef(hr, temp)[0, 1] if len(hr) > 1 else 0
    hr_motion_corr = np.corrcoef(hr, motion_mag)[0, 1] if len(hr) > 1 else 0
    temp_motion_corr = np.corrcoef(temp, motion_mag)[0, 1] if len(temp) > 1 else 0
    
    features['hr_temp_corr'] = 0 if np.isnan(hr_temp_corr) else hr_temp_corr
    features['hr_motion_corr'] = 0 if np.isnan(hr_motion_corr) else hr_motion_corr
    features['temp_motion_corr'] = 0 if np.isnan(temp_motion_corr) else temp_motion_corr
    
    # Spectral Features (2)
    features['hr_spectral_energy'] = compute_spectral_energy(hr)
    features['motion_spectral_energy'] = compute_spectral_energy(motion_mag)
    
    # Additional Statistical Features (3)
    features['hr_iqr'] = np.percentile(hr, 75) - np.percentile(hr, 25)
    features['motion_iqr'] = np.percentile(motion_mag, 75) - np.percentile(motion_mag, 25)
    features['hr_cv'] = np.std(hr) / (np.mean(hr) + 1e-10)
    
    return features

# ==================== ALERT GENERATION ====================

def generate_alert_message(readings: List[VitalReading], features: dict, is_anomaly: bool) -> AlertResponse:
    """Generate descriptive alert message based on vital signs analysis."""
    
    hr_mean = features['hr_mean']
    temp_mean = features['temp_mean']
    motion_stillness = features['motion_stillness']
    hr_slope = features['hr_slope']
    temp_slope = features['temp_slope']
    motion_max = features['motion_energy_max']
    
    # Determine time duration
    time_duration = len(readings)  # seconds (assuming 1Hz)
    
    # Collect issues
    issues = []
    severity = "normal"
    recommendations = []
    
    # Heart rate analysis
    if hr_mean < THRESHOLDS['heart_rate']['critical_low']:
        issues.append(f"Heart Rate critically low at {hr_mean:.1f} BPM")
        severity = "critical"
        recommendations.append("Seek immediate medical attention")
    elif hr_mean < THRESHOLDS['heart_rate']['low']:
        issues.append(f"Heart Rate below normal at {hr_mean:.1f} BPM")
        if severity != "critical":
            severity = "warning"
        recommendations.append("Monitor heart rate closely")
    elif hr_mean > THRESHOLDS['heart_rate']['critical_high']:
        issues.append(f"Heart Rate critically high at {hr_mean:.1f} BPM")
        severity = "critical"
        recommendations.append("Seek immediate medical attention")
    elif hr_mean > THRESHOLDS['heart_rate']['high']:
        issues.append(f"Heart Rate elevated at {hr_mean:.1f} BPM")
        if severity != "critical":
            severity = "warning"
        recommendations.append("Rest and monitor heart rate")
    
    # Temperature analysis
    if temp_mean < THRESHOLDS['temperature']['critical_low']:
        issues.append(f"Temperature critically low at {temp_mean:.1f}°C (Hypothermia)")
        severity = "critical"
        recommendations.append("Warm the patient immediately")
    elif temp_mean < THRESHOLDS['temperature']['low']:
        issues.append(f"Temperature below normal at {temp_mean:.1f}°C")
        if severity != "critical":
            severity = "warning"
        recommendations.append("Keep patient warm")
    elif temp_mean > THRESHOLDS['temperature']['critical_high']:
        issues.append(f"Temperature critically high at {temp_mean:.1f}°C (High Fever)")
        severity = "critical"
        recommendations.append("Administer fever reduction measures immediately")
    elif temp_mean > THRESHOLDS['temperature']['high']:
        issues.append(f"Temperature elevated at {temp_mean:.1f}°C (Fever)")
        if severity != "critical":
            severity = "warning"
        recommendations.append("Monitor temperature, consider antipyretics")
    
    # Motion/Stillness analysis
    if motion_stillness > THRESHOLDS['motion_stillness']['high']:
        issues.append(f"Patient unusually still ({motion_stillness*100:.1f}% immobile)")
        if severity == "normal":
            severity = "warning"
        recommendations.append("Check on patient's responsiveness")
    
    # Sudden motion spike (possible fall)
    if motion_max > 2.0:
        issues.append(f"High motion spike detected (magnitude: {motion_max:.2f}g) - possible fall")
        severity = "critical"
        recommendations.append("Check patient for fall-related injuries")
    
    # Declining trends
    if hr_slope < -0.5:
        issues.append(f"Heart Rate declining rapidly")
        if severity == "normal":
            severity = "warning"
        recommendations.append("Monitor cardiac status")
    
    if temp_slope < -0.02:
        issues.append(f"Temperature dropping")
        if severity == "normal":
            severity = "warning"
        recommendations.append("Prevent further heat loss")
    
    # Model detected anomaly but no clear threshold violation
    if is_anomaly and len(issues) == 0:
        issues.append("Abnormal vital sign pattern detected by AI model")
        if severity == "normal":
            severity = "warning"
        recommendations.append("Review vital signs for unusual patterns")
    
    # Build message
    if len(issues) == 0:
        message = f"✅ Vitals normal - HR: {hr_mean:.1f} BPM, Temp: {temp_mean:.1f}°C"
        severity = "normal"
    else:
        issue_str = " and ".join(issues)
        message = f"🚨 Alert! {issue_str} for {time_duration} seconds"
    
    if not recommendations:
        recommendations = ["Continue routine monitoring"]
    
    return AlertResponse(
        alert=is_anomaly or severity != "normal",
        severity=severity,
        message=message,
        details={
            "heart_rate_mean": round(hr_mean, 2),
            "heart_rate_min": round(features['hr_min'], 2),
            "heart_rate_max": round(features['hr_max'], 2),
            "temperature_mean": round(temp_mean, 2),
            "temperature_min": round(features['temp_min'], 2),
            "temperature_max": round(features['temp_max'], 2),
            "motion_stillness_pct": round(motion_stillness * 100, 2),
            "motion_max": round(motion_max, 4),
            "hr_trend": "declining" if hr_slope < -0.1 else "rising" if hr_slope > 0.1 else "stable",
            "temp_trend": "declining" if temp_slope < -0.01 else "rising" if temp_slope > 0.01 else "stable",
            "window_duration_sec": time_duration,
            "issues_detected": issues
        },
        timestamp=datetime.now().isoformat(),
        anomaly_score=1.0 if is_anomaly else 0.0,
        recommendations=recommendations
    )

# ==================== FASTAPI APP ====================

app = FastAPI(
    title="Vitals Anomaly Detection API",
    description="Real-time physiological monitoring with ML-powered anomaly detection",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
class AppState:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.start_time = datetime.now()
        self.total_predictions = 0
        self.total_alerts = 0
        self.streaming_buffers: Dict[str, deque] = {}  # device_id -> buffer
        self.alert_history: deque = deque(maxlen=100)
        self.consecutive_anomalies: Dict[str, int] = {}  # For temporal confirmation

state = AppState()

# ==================== STARTUP/SHUTDOWN ====================

@app.on_event("startup")
async def load_model():
    """Load the trained model on startup."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_path = os.path.join(script_dir, 'best_anomaly_model.joblib')
    scaler_path = os.path.join(script_dir, 'best_anomaly_scaler.joblib')
    features_path = os.path.join(script_dir, 'enhanced_feature_names.joblib')
    
    try:
        state.model = joblib.load(model_path)
        state.scaler = joblib.load(scaler_path)
        state.feature_names = joblib.load(features_path)
        print("✅ Model loaded successfully!")
        print(f"   Features: {len(state.feature_names)}")
    except FileNotFoundError as e:
        print(f"⚠️ Model files not found: {e}")
        print("   Run advanced_anomaly_detector.py first to train the model")

# ==================== ENDPOINTS ====================

@app.get("/", response_model=HealthStatus)
async def root():
    """Health check endpoint."""
    uptime = (datetime.now() - state.start_time).total_seconds()
    return HealthStatus(
        status="healthy" if state.model else "model_not_loaded",
        uptime=uptime,
        total_predictions=state.total_predictions,
        total_alerts=state.total_alerts,
        model_loaded=state.model is not None
    )

@app.get("/health")
async def health_check():
    """Simple health check."""
    return {"status": "ok", "model_loaded": state.model is not None}

@app.post("/predict", response_model=AlertResponse)
async def predict_anomaly(batch: VitalsBatch):
    """
    Analyze a batch of vital sign readings for anomalies.
    
    Requires at least 10 readings for meaningful analysis.
    Recommended: 60 readings (1 minute at 1Hz).
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")
    
    if len(batch.readings) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 readings for analysis")
    
    # Extract features
    features = extract_features(batch.readings)
    
    # Ensure feature order matches training
    feature_vector = np.array([features[name] for name in state.feature_names]).reshape(1, -1)
    
    # Scale features
    feature_scaled = state.scaler.transform(feature_vector)
    
    # Predict
    prediction = state.model.predict(feature_scaled)[0]
    is_anomaly = prediction == 1
    
    # Update counters
    state.total_predictions += 1
    
    # Temporal confirmation (2 consecutive anomalies needed)
    device_key = f"{batch.device_id}_{batch.patient_id}"
    if is_anomaly:
        state.consecutive_anomalies[device_key] = state.consecutive_anomalies.get(device_key, 0) + 1
    else:
        state.consecutive_anomalies[device_key] = 0
    
    # Confirm anomaly only if 2+ consecutive
    confirmed_anomaly = state.consecutive_anomalies.get(device_key, 0) >= 2
    
    # Generate alert
    alert = generate_alert_message(batch.readings, features, confirmed_anomaly)
    
    if alert.alert:
        state.total_alerts += 1
        state.alert_history.append({
            "timestamp": alert.timestamp,
            "device_id": batch.device_id,
            "patient_id": batch.patient_id,
            "severity": alert.severity,
            "message": alert.message
        })
    
    return alert

@app.post("/stream", response_model=AlertResponse)
async def stream_reading(reading: StreamingReading):
    """
    Process a single streaming reading.
    
    Buffers readings and analyzes when window is full (60 readings).
    Returns current status (may not be anomaly if buffer not full).
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    device_key = f"{reading.device_id}_{reading.patient_id}"
    
    # Initialize buffer if needed
    if device_key not in state.streaming_buffers:
        state.streaming_buffers[device_key] = deque(maxlen=WINDOW_SIZE)
    
    # Add reading to buffer
    vital = VitalReading(
        timestamp=datetime.now().timestamp(),
        heart_rate=reading.heart_rate,
        temperature=reading.temperature,
        x=reading.x,
        y=reading.y,
        z=reading.z
    )
    state.streaming_buffers[device_key].append(vital)
    
    buffer = state.streaming_buffers[device_key]
    
    # If buffer is full, analyze
    if len(buffer) >= WINDOW_SIZE:
        readings = list(buffer)
        features = extract_features(readings)
        feature_vector = np.array([features[name] for name in state.feature_names]).reshape(1, -1)
        feature_scaled = state.scaler.transform(feature_vector)
        prediction = state.model.predict(feature_scaled)[0]
        is_anomaly = prediction == 1
        
        state.total_predictions += 1
        
        # Temporal confirmation
        if is_anomaly:
            state.consecutive_anomalies[device_key] = state.consecutive_anomalies.get(device_key, 0) + 1
        else:
            state.consecutive_anomalies[device_key] = 0
        
        confirmed_anomaly = state.consecutive_anomalies.get(device_key, 0) >= 2
        
        alert = generate_alert_message(readings, features, confirmed_anomaly)
        
        if alert.alert:
            state.total_alerts += 1
        
        return alert
    else:
        # Buffer not full yet
        return AlertResponse(
            alert=False,
            severity="normal",
            message=f"Buffering... ({len(buffer)}/{WINDOW_SIZE} readings)",
            details={
                "buffer_size": len(buffer),
                "required": WINDOW_SIZE,
                "latest_hr": reading.heart_rate,
                "latest_temp": reading.temperature
            },
            timestamp=datetime.now().isoformat(),
            anomaly_score=0.0,
            recommendations=["Continue sending readings"]
        )

@app.get("/alerts/history")
async def get_alert_history(limit: int = 20):
    """Get recent alert history."""
    alerts = list(state.alert_history)[-limit:]
    return {
        "total_alerts": state.total_alerts,
        "recent_alerts": alerts
    }

@app.delete("/stream/buffer/{device_id}")
async def clear_buffer(device_id: str):
    """Clear the streaming buffer for a device."""
    keys_to_remove = [k for k in state.streaming_buffers.keys() if k.startswith(device_id)]
    for key in keys_to_remove:
        del state.streaming_buffers[key]
        if key in state.consecutive_anomalies:
            del state.consecutive_anomalies[key]
    return {"message": f"Buffer cleared for {device_id}", "keys_removed": len(keys_to_remove)}

@app.get("/model/info")
async def model_info():
    """Get information about the loaded model."""
    if state.model is None:
        return {"status": "not_loaded"}
    
    return {
        "status": "loaded",
        "model_type": type(state.model).__name__,
        "feature_count": len(state.feature_names) if state.feature_names else 0,
        "features": state.feature_names,
        "thresholds": THRESHOLDS
    }

@app.post("/analyze/quick")
async def quick_analyze(
    heart_rate: float,
    temperature: float,
    motion_level: float = 0.05
):
    """
    Quick analysis with minimal input (single reading).
    Uses synthetic window for rough assessment.
    """
    # Generate synthetic window with slight variations
    readings = []
    for i in range(WINDOW_SIZE):
        readings.append(VitalReading(
            timestamp=i,
            heart_rate=heart_rate + np.random.normal(0, 2),
            temperature=temperature + np.random.normal(0, 0.1),
            x=np.random.normal(0, motion_level),
            y=np.random.normal(0, motion_level),
            z=np.random.normal(0, motion_level)
        ))
    
    batch = VitalsBatch(readings=readings)
    return await predict_anomaly(batch)

# ==================== MAIN ====================

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print("="*60)
    print("VITALS ANOMALY DETECTION API")
    print("="*60)
    print(f"\nStarting server on port {port}...")
    print(f"API Documentation: http://localhost:{port}/docs")
    print("="*60)
    uvicorn.run(app, host="0.0.0.0", port=port)
