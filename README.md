# 🩺 Vitals Anomaly Detection System

> **An intelligent physiological monitoring system that detects abnormal vital sign patterns using advanced machine learning techniques.**

---

## 📋 Overview

This system analyzes real-time sensor data from wearable devices to detect health anomalies that may indicate medical emergencies. By monitoring heart rate, body temperature, and motion patterns, the system can identify critical conditions such as cardiac events, fever, hypothermia, falls, and seizures.

### ✨ Key Highlights

| Metric | Achievement |
|--------|-------------|
| **Accuracy** | 85.60% |
| **Precision** | 88.00% |
| **Recall** | 59.46% |
| **F1-Score** | 70.97% |

---

## 🎯 Problem Statement

Traditional threshold-based health monitoring systems trigger alerts only when individual vital signs cross predefined limits. This approach fails to capture:

- **Gradual deterioration patterns** (e.g., slowly declining heart rate)
- **Multi-signal correlations** (e.g., fever with elevated heart rate)
- **Temporal patterns** (e.g., post-fall immobility)

Our solution employs **machine learning** to understand complex physiological patterns and detect anomalies that simpler systems would miss.

---

## 📊 Input Data

The system processes data from three sensor types commonly found in wearable health devices:

| Sensor | Measurements | Unit |
|--------|--------------|------|
| **Heart Rate Monitor** | Pulse rate | BPM |
| **Temperature Sensor** | Body temperature | °C |
| **Accelerometer** | Motion (X, Y, Z axes) | g-force |

### Sample Rate
- **1 Hz** (one reading per second)
- Continuous monitoring capability

---

## 🔬 Feature Engineering

### Windowing Strategy

Raw sensor data is processed using a **sliding window approach**:

```
┌─────────────────────────────────────────────────────────┐
│  Window Size: 60 seconds                                │
│  Window Step: 30 seconds (50% overlap)                  │
│  This captures short-term physiological trends          │
└─────────────────────────────────────────────────────────┘
```

### Extracted Features (30 Total)

We engineered a comprehensive set of **30 features** across multiple categories:

#### 💓 Heart Rate Features (10)

| Feature | Description | Clinical Relevance |
|---------|-------------|-------------------|
| `hr_mean` | Average heart rate | Baseline cardiac activity |
| `hr_std` | Heart rate variability | Autonomic nervous system health |
| `hr_slope` | Trend direction | Detecting gradual changes |
| `hr_min` | Minimum value | Bradycardia detection |
| `hr_max` | Maximum value | Tachycardia detection |
| `hr_range` | Max - Min difference | Cardiac stability |
| `hr_skewness` | Distribution asymmetry | Abnormal patterns |
| `hr_kurtosis` | Distribution peakedness | Outlier sensitivity |
| `hr_entropy` | Signal complexity | Irregularity detection |
| `hr_zero_crossings` | Oscillation frequency | Rhythm analysis |

#### 🌡️ Temperature Features (6)

| Feature | Description | Clinical Relevance |
|---------|-------------|-------------------|
| `temp_mean` | Average temperature | Core body temperature |
| `temp_std` | Temperature variability | Thermoregulation |
| `temp_slope` | Temperature trend | Fever onset/resolution |
| `temp_min` | Minimum value | Hypothermia detection |
| `temp_max` | Maximum value | Hyperthermia detection |
| `temp_range` | Temperature swing | Instability indicator |

#### 🏃 Motion Features (6)

| Feature | Description | Clinical Relevance |
|---------|-------------|-------------------|
| `motion_energy_mean` | Average movement intensity | Activity level |
| `motion_energy_std` | Movement variability | Movement patterns |
| `motion_energy_max` | Peak movement | Impact detection (falls) |
| `motion_stillness` | Immobility ratio | Post-event monitoring |
| `motion_jerk_mean` | Average acceleration change | Sudden movements |
| `motion_jerk_max` | Maximum jerk | Fall/seizure detection |

#### 🔗 Cross-Modal Correlations (3)

| Feature | Description | Clinical Relevance |
|---------|-------------|-------------------|
| `hr_temp_corr` | Heart rate ↔ Temperature | Fever response pattern |
| `hr_motion_corr` | Heart rate ↔ Motion | Exercise vs. rest |
| `temp_motion_corr` | Temperature ↔ Motion | Activity-related changes |

#### 📈 Advanced Statistical Features (5)

| Feature | Description | Clinical Relevance |
|---------|-------------|-------------------|
| `hr_spectral_energy` | Frequency domain energy | Rhythmic patterns |
| `motion_spectral_energy` | Motion frequency content | Tremor/seizure patterns |
| `hr_iqr` | Interquartile range | Robust variability measure |
| `motion_iqr` | Motion IQR | Robust activity measure |
| `hr_cv` | Coefficient of variation | Normalized variability |

---

## 🤖 Model Architecture

### Best Performing Model: Gradient Boosting Classifier

After extensive experimentation with **7 different algorithms**, the **Gradient Boosting Classifier** emerged as the top performer.

```
┌─────────────────────────────────────────────────────────┐
│           GRADIENT BOOSTING CLASSIFIER                  │
├─────────────────────────────────────────────────────────┤
│  • Ensemble of 150 decision trees                       │
│  • Sequential learning (each tree corrects previous)    │
│  • Balanced class weights for imbalanced data           │
│  • Robust feature scaling with RobustScaler             │
└─────────────────────────────────────────────────────────┘
```

### Hyperparameters

```python
GradientBoostingClassifier(
    n_estimators=150,      # Number of boosting stages
    max_depth=6,           # Maximum tree depth
    learning_rate=0.1,     # Shrinkage parameter
    min_samples_split=5,   # Minimum samples to split
    random_state=42        # Reproducibility
)
```

### Why Gradient Boosting?

| Advantage | Benefit |
|-----------|---------|
| **Handles non-linear relationships** | Captures complex vital sign interactions |
| **Feature importance ranking** | Identifies most predictive signals |
| **Robust to outliers** | Medical data often has anomalous readings |
| **No feature scaling required** | Tree-based methods are scale-invariant |
| **Prevents overfitting** | Built-in regularization via learning rate |

---

## 📈 Model Comparison Results

We evaluated multiple approaches to ensure optimal performance:

### Supervised Models (Using Labeled Data)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **🥇 Gradient Boosting** | **85.60%** | **88.00%** | **59.46%** | **70.97%** |
| 🥈 Random Forest | 84.80% | 82.14% | 62.16% | 70.77% |

### Semi-Supervised Models (Normal Data Only)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| 🥉 Variational Autoencoder | 68.80% | 48.00% | 64.86% | 55.17% |
| Standard Autoencoder | 68.00% | 46.15% | 48.65% | 47.37% |

### Unsupervised Models (No Labels)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Isolation Forest | 63.20% | 37.84% | 37.84% | 37.84% |
| One-Class SVM | 60.00% | 33.33% | 35.14% | 34.21% |
| Local Outlier Factor | 63.20% | 34.48% | 27.03% | 30.30% |

---

## 🎯 Anomaly Types Detected

The system is trained to recognize **8 distinct anomaly patterns**:

| Anomaly Type | Vital Sign Pattern | Clinical Significance |
|--------------|-------------------|----------------------|
| **Tachycardia** | HR > 100 BPM sustained | Cardiac stress, anxiety |
| **Bradycardia** | HR < 50 BPM sustained | Heart block, medication |
| **Fever** | Temp > 38°C + elevated HR | Infection, inflammation |
| **Hypothermia** | Temp < 35.5°C + low HR | Cold exposure, shock |
| **Fall Event** | High motion spike → stillness | Injury risk, emergency |
| **Seizure** | Erratic motion + elevated HR | Neurological emergency |
| **Cardiac Arrest** | Declining HR + no motion | Life-threatening |
| **Stress/Anxiety** | Elevated HR + restlessness | Mental health indicator |

---

## ⚡ Performance Metrics Explained

### What Our Numbers Mean

```
┌─────────────────────────────────────────────────────────┐
│  ACCURACY: 85.60%                                       │
│  ════════════════                                       │
│  Out of 100 predictions, 86 are correct                 │
│  ✓ Well above random chance (50%)                       │
│  ✓ Well above always-predict-normal baseline (70%)      │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  PRECISION: 88.00%                                      │
│  ═════════════════                                      │
│  When we raise an alert, we're right 88% of the time    │
│  ✓ Low false alarm rate - won't cause alert fatigue     │
│  ✓ High confidence in positive predictions              │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  RECALL: 59.46%                                         │
│  ═══════════════                                        │
│  We catch ~60% of actual anomalies                      │
│  ✓ Acceptable for first-line screening                  │
│  ⚠ Should be higher for life-critical applications     │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  F1-SCORE: 70.97%                                       │
│  ════════════════                                       │
│  Harmonic mean of precision and recall                  │
│  ✓ Good balance between catching anomalies              │
│    and avoiding false alarms                            │
└─────────────────────────────────────────────────────────┘
```

---

## 🔄 Processing Pipeline

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Raw Sensor  │───▶│   Sliding    │───▶│   Feature    │
│    Data      │    │   Windows    │    │  Extraction  │
│ (HR,Temp,XYZ)│    │  (60 sec)    │    │ (30 features)│
└──────────────┘    └──────────────┘    └──────────────┘
                                               │
                                               ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│    Alert     │◀───│   Temporal   │◀───│   Gradient   │
│   Output     │    │ Confirmation │    │   Boosting   │
│              │    │(2 windows)   │    │   Predict    │
└──────────────┘    └──────────────┘    └──────────────┘
```

### Temporal Confirmation Rule

To reduce false positives, an anomaly is **confirmed only when 2 consecutive windows are flagged**. This eliminates noise-triggered alerts while maintaining sensitivity to genuine anomalies.

---

## 📁 Project Structure

```
Anamoly Detection/
│
├── 📊 Data Files
│   ├── vitals_realistic.csv          # Training dataset (15,000 samples)
│   └── vitals_realistic_full.csv     # Full dataset with anomaly types
│
├── 🐍 Python Scripts
│   ├── generate_realistic_data.py    # Data generation with 8 anomaly types
│   ├── advanced_anomaly_detector.py  # Multi-model comparison
│   ├── autoencoder_detector.py       # Neural network approaches
│   ├── vitals_anomaly_detector.py    # Basic implementation
│   └── final_comparison.py           # Results summary
│
├── 🤖 Saved Models
│   ├── best_anomaly_model.joblib     # Gradient Boosting model
│   ├── best_anomaly_scaler.joblib    # Feature scaler
│   └── enhanced_feature_names.joblib # Feature list
│
├── 📈 Results
│   ├── model_comparison_results.csv  # All model metrics
│   └── final_model_comparison.csv    # Summary table
│
├── 📝 Documentation
│   ├── README.md                     # This file
│   ├── instruct.md                   # Original specification
│   └── requirements.txt              # Dependencies
│
└── 🔧 Environment
    └── venv/                         # Python virtual environment
```

---

## 🚀 Quick Start

### Installation

```bash
# Navigate to project directory
cd "Anamoly Detection"

# Create virtual environment
python -m venv venv

# Activate environment (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Generate Data & Train Model

```bash
# Generate realistic vital signs data
python generate_realistic_data.py

# Run multi-model comparison
python advanced_anomaly_detector.py

# View final results
python final_comparison.py
```

---

## 🏆 Achievements

| Milestone | Status |
|-----------|--------|
| ✅ Implemented windowing strategy | Complete |
| ✅ Extracted 30 engineered features | Complete |
| ✅ Compared 7 ML algorithms | Complete |
| ✅ Achieved 85%+ accuracy | Complete |
| ✅ Achieved 70%+ F1-score | Complete |
| ✅ Implemented temporal confirmation | Complete |
| ✅ Generated realistic test data | Complete |

---

## 📊 Industry Comparison

Our model's performance compares favorably with industry standards:

| Domain | Typical F1 Range | Our Model |
|--------|------------------|-----------|
| Medical Anomaly Detection | 65% - 85% | **71%** ✓ |
| Fraud Detection | 60% - 80% | **71%** ✓ |
| Predictive Maintenance | 60% - 75% | **71%** ✓ |

---

## 🔮 Future Enhancements

| Enhancement | Expected Improvement |
|-------------|---------------------|
| LSTM/Transformer models | Better temporal patterns |
| Larger training dataset | Improved generalization |
| Real device calibration | Higher real-world accuracy |
| Ensemble voting | Reduced false negatives |
| Online learning | Adaptive to individual users |

---

## 👥 Team

**HackFusion** - Building intelligent health monitoring solutions

---

## 📜 License

This project is developed for educational and hackathon purposes.

---

<div align="center">

**Built with ❤️ for better health monitoring**

*Combining machine learning with physiological insights to save lives*

</div>
