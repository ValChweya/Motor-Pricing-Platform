# Motor Insurance Actuarial Pricing Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](https://www.docker.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.108.0-009688.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![KDPA Compliant](https://img.shields.io/badge/KDPA-§26_Compliant-green.svg)](http://kenyalaw.org/kl/fileadmin/pdfdownloads/Acts/2019/TheDataProtectionAct_No24of2019.pdf)

**A production-grade, AI-powered underwriting platform for motor insurance claim frequency prediction, built for the Kenyan market with regulatory compliance at its core.**

---

## 📖 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Technical Innovations](#technical-innovations)
- [Quick Start (Docker)](#quick-start-docker)
- [Human-in-the-Loop Override](#human-in-the-loop-override)
- [Regulatory Compliance](#regulatory-compliance)
- [Performance Benchmarks](#performance-benchmarks)
- [API Documentation](#api-documentation)
- [Repository Structure](#repository-structure)
- [Research Background](#research-background)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## 🎯 Overview

This project represents the culmination of a Master's research program at **Strathmore University** investigating the application of machine learning to motor insurance pricing in Kenya. What began as an academic exploration has evolved into a **production-ready underwriting platform** that combines cutting-edge ML with regulatory compliance.

### The Journey: Research → Production

```
Academic Research (2024-2025)
├── Comparative ML Study (XGBoost vs GLM)
├── CRISP-DM Methodology
├── Statistical Validation (Friedman, Wilcoxon)
└── SHAP Interpretability Analysis

         ↓

Production Engineering (2026)
├── Decoupled Architecture (FastAPI + Streamlit)
├── Docker Containerization
├── KDPA §26 Compliance Framework
├── Human-in-the-Loop Override System
└── Real-Time Explainable AI Integration
```

**This repository is the "Clean Room" public version** — containing synthetic data, production code, and full documentation suitable for academic examination and industry adoption.

---

## 🏗️ Architecture

### Decoupled Services Design

```
┌─────────────────────────────────────────────────────────────────┐
│                    PRODUCTION ECOSYSTEM                          │
└─────────────────────────────────────────────────────────────────┘

┌────────────────────────┐         ┌────────────────────────┐
│   STREAMLIT FRONTEND   │◄───────►│   FASTAPI BACKEND      │
│   "The Face"           │  REST   │   "The Brain"          │
│                        │   API   │                        │
│  • Underwriting UI     │         │  • Model Inference     │
│  • KPI Dashboard       │         │  • Prediction Engine   │
│  • SHAP Visualizations │         │  • Data Validation     │
│  • HITL Override       │         │  • API Documentation   │
│                        │         │                        │
│  Port: 8501           │         │  Port: 8000            │
└────────────┬───────────┘         └──────────┬─────────────┘
             │                                │
             └────────────┬───────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   DOCKER CONTAINER    │
              │                       │
              │  • Python 3.10        │
              │  • XGBoost 2.0.3      │
              │  • SHAP 0.43.0        │
              │  • Parquet Data       │
              │                       │
              │  Single Command:      │
              │  docker-compose up    │
              └───────────────────────┘
```

![1774561781325](image/README_UPDATED_PRODUCTION/1774561781325.png)

### Why This Architecture?

| Traditional Monolith | Our Production System |
|---------------------|----------------------|
| Single Python script | Decoupled microservices |
| CSV data loading (~60MB) | Parquet compression (~5MB) |
| Manual dependency installation | Docker "works everywhere" guarantee |
| No API for integration | RESTful API with OpenAPI docs |
| Dashboard-only deployment | Multi-channel access (Web + API) |

---

## ✨ Key Features

### 1. **Advanced Machine Learning Pipeline**

- **Two-Stage Inference:**
  - **Stage 1:** XGBoost Classifier → Risk tier classification (Low/Medium/High/Very High)
  - **Stage 2:** XGBoost Regressor → Precise claim frequency prediction
- **Ensemble Validation:** Random Forest and Poisson GLM provide prediction cross-validation
- **Temporal Stability:** Models validated across pre-COVID, COVID, and post-COVID periods

### 2. **Explainable AI (XAI) Integration**

```python
# Every prediction comes with a SHAP explanation
prediction = {
    "claim_frequency": 0.15,
    "recommended_premium": 45000,
    "shap_waterfall": {
        "cover_type": +0.05,      # Comprehensive coverage increases risk
        "log_sum_insured": +0.03,  # Higher value increases exposure
        "vehicle_age": -0.02,      # 5-year-old vehicle reduces risk
        "driver_age": -0.01        # 35-year-old driver reduces risk
    }
}
```

- **Waterfall Plots:** Show exactly how each feature contributed to the final premium
- **Beeswarm Plots:** Population-level feature importance
- **Dependence Plots:** Reveal non-linear relationships (e.g., driver age U-curve)

### 3. **Human-in-the-Loop (HITL) Override System**

**KDPA §26(2) Compliance:** The Kenya Data Protection Act mandates that automated decisions affecting individuals must allow for human intervention. Our HITL system satisfies this requirement.

```
ML Prediction Flow with HITL Safeguards:
────────────────────────────────────────

1. AI Prediction
   XGBoost generates initial premium: KES 45,000
   ↓

2. GLM Validation Backstop
   Traditional actuarial model validates: KES 42,000
   Variance: 6.7% (within acceptable range ✓)
   ↓

3. Underwriter Review
   Dashboard displays:
   • ML Prediction: KES 45,000
   • GLM Benchmark: KES 42,000
   • SHAP Explanation: Cover type (+35%), Sum insured (+21%)
   ↓

4. Human Decision
   Option A: Accept ML prediction (auto-quote)
   Option B: Manual override (with justification)
   ↓

5. Audit Trail
   All decisions logged with:
   • Prediction ID
   • Underwriter ID (anonymized)
   • Override reason (if applicable)
   • Timestamp
   • Final premium issued
```

**Key HITL Features:**
- ✅ **Mandatory Underwriter Review** for high-value policies (>KES 5M sum insured)
- ✅ **Override Justification Required** (free text + dropdown categories)
- ✅ **Audit Trail Logging** (KDPA §26(3) compliance)
- ✅ **Variance Alerts** when ML diverges >20% from GLM
- ✅ **Escalation Workflow** for very high-risk predictions

### 4. **Production-Grade Data Pipeline**

- **Apache Parquet Format:**
  - **Before:** CSV files (60.3 MB) → slow loading, version control bloat
  - **After:** Parquet files (4.8 MB) → 12× smaller, 5× faster loading
- **Column-Level Encryption:** Sensitive fields encrypted at rest
- **Schema Validation:** Pydantic models ensure type safety
- **Automated Anonymization:** Pre-commit hooks prevent PII leakage

### 5. **Regulatory Compliance Framework**

```
KDPA §26 Compliance Checklist:
───────────────────────────────

[✓] Right to Human Review (HITL Override)
[✓] Right to Explanation (SHAP Waterfall Plots)
[✓] Right to Challenge Decisions (Override Workflow)
[✓] Audit Trail (All predictions logged)
[✓] Data Minimization (Only necessary features)
[✓] Purpose Limitation (Underwriting only)
[✓] Transparency (Open-source algorithm)
```

---

## 🚀 Quick Start (Docker)

### Prerequisites

- **Docker Desktop** (Windows/Mac) or **Docker Engine** (Linux)
- **Git**
- **4 GB RAM** minimum (8 GB recommended)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/ValChweya/Motor-Pricing-Platform.git
cd Motor-Pricing-Platform

# 2. Launch the ecosystem (single command!)
docker-compose up --build

# 3. Wait for services to start (~2-3 minutes first time)
# You'll see:
# ✓ streamlit_1 | Streamlit running on http://0.0.0.0:8501
# ✓ api_1       | Uvicorn running on http://0.0.0.0:8000
```

### Access the Platform

- **🎨 Underwriting Dashboard:** [http://localhost:8501](http://localhost:8501)
- **📚 API Documentation (Swagger):** [http://localhost:8000/docs](http://localhost:8000/docs)
- **🔍 API Health Check:** [http://localhost:8000/health](http://localhost:8000/health)

### Alternative: Non-Docker Installation

<details>
<summary>Click to expand manual installation steps</summary>

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start FastAPI backend (Terminal 1)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 4. Start Streamlit frontend (Terminal 2)
streamlit run streamlit_app/app.py
```

</details>

---

## 🧑‍💼 Human-in-the-Loop Override

### The Problem: Fully Automated Decisions

Many insurers deploy ML models that make autonomous pricing decisions without human oversight. This creates three problems:

1. **Regulatory Risk:** Violates KDPA §26(2) requiring human review of automated decisions
2. **Black Box Opacity:** Underwriters don't understand why specific premiums are recommended
3. **Edge Case Failures:** ML models can fail catastrophically on unusual inputs

### Our Solution: Transparent, Supervised AI

```
┌─────────────────────────────────────────────────────────────┐
│            HITL DASHBOARD WORKFLOW                          │
└─────────────────────────────────────────────────────────────┘

Step 1: Underwriter Inputs Policy Details
┌────────────────────────────────────────┐
│ Driver Age:        35                  │
│ Vehicle Make:      Toyota Corolla      │
│ Cover Type:        Comprehensive       │
│ Sum Insured:       KES 2,500,000       │
│                                         │
│         [Generate Quote] ──────────────┼──► ML Models Run
└────────────────────────────────────────┘

Step 2: Multi-Model Prediction Display
┌────────────────────────────────────────────────────────────┐
│ 🤖 XGBoost Prediction:    KES 45,000 (Claim Freq: 0.15)   │
│ 🌲 Random Forest:         KES 43,200 (Claim Freq: 0.14)   │
│ 📊 GLM Benchmark:         KES 42,000 (Claim Freq: 0.11)   │
│                                                            │
│ ⚠️ Variance Alert: XGBoost is 7.1% higher than GLM       │
└────────────────────────────────────────────────────────────┘

Step 3: SHAP Explanation Panel
┌────────────────────────────────────────────────────────────┐
│ Why was KES 45,000 recommended?                           │
│                                                            │
│ Feature Contributions (Waterfall Plot):                   │
│                                                            │
│  Base Premium:                  KES 30,000  ────────────  │
│  + Cover Type (Comprehensive):  +KES 10,500  (35%)   ▲   │
│  + Log Sum Insured (14.73):     +KES  6,300  (21%)   ▲   │
│  - Vehicle Age (5 years):       -KES  2,100  (7%)    ▼   │
│  - Driver Age (35):             -KES  1,200  (4%)    ▼   │
│  + Other factors:               +KES  1,500  (5%)    ▲   │
│                                 ─────────────────────────  │
│  Final Premium:                 KES 45,000                │
│                                                            │
│ 💡 Key Driver: Comprehensive cover adds 35% to premium    │
└────────────────────────────────────────────────────────────┘

Step 4: Underwriter Decision Interface
┌────────────────────────────────────────────────────────────┐
│ Decision Options:                                          │
│                                                            │
│ ○ Accept ML Recommendation (KES 45,000)                   │
│ ○ Accept GLM Benchmark (KES 42,000)                       │
│ ● Manual Override                                          │
│                                                            │
│   Override Amount: [KES 40,000    ]                       │
│                                                            │
│   Justification (required):                                │
│   ┌──────────────────────────────────────────────────┐   │
│   │ Customer is a preferred client with 5-year       │   │
│   │ claim-free history. Applying 11% loyalty         │   │
│   │ discount to align with company retention policy. │   │
│   └──────────────────────────────────────────────────┘   │
│                                                            │
│   Override Category: [Loyalty Discount ▼]                 │
│                                                            │
│   [Submit Decision & Generate Policy]                      │
└────────────────────────────────────────────────────────────┘

Step 5: Audit Trail (Automated)
┌────────────────────────────────────────────────────────────┐
│ ✓ Decision logged to audit database                        │
│                                                            │
│ Audit Record #20260325-1432:                              │
│ • Prediction ID:        pred_a7f3c2e1                     │
│ • Underwriter:          UW-0042 (anonymized)              │
│ • ML Prediction:        KES 45,000                        │
│ • GLM Benchmark:        KES 42,000                        │
│ • Final Decision:       KES 40,000 (Manual Override)      │
│ • Override Reason:      Loyalty Discount                  │
│ • Justification:        [Text stored]                      │
│ • Timestamp:            2026-03-25 14:32 UTC              │
│ • KDPA Compliant:       ✓ §26(2) & §26(3)                │
└────────────────────────────────────────────────────────────┘
```

### HITL Benefits

| Stakeholder | Benefit |
|-------------|---------|
| **Regulators (IRA/ODPC)** | Full audit trail proves KDPA §26 compliance |
| **Underwriters** | Maintain professional autonomy + explainable AI support |
| **Actuaries** | GLM benchmark prevents ML "drift" from established practices |
| **Policyholders** | Right to challenge automated decisions (KDPA §26(2)(b)) |
| **IT/MLOps Teams** | Captures override patterns to improve future models |

### Override Analytics

The system tracks override patterns to identify when humans consistently outperform AI:

```python
# Example: Override pattern detection
override_analysis = {
    "total_quotes": 1547,
    "auto_accepted": 1289,  # 83.3% - ML performs well
    "manual_overrides": 258,  # 16.7% - Human intervention
    
    "override_reasons": {
        "Loyalty Discount": 87,       # Most common
        "Risk Appetite Adjustment": 62,
        "Market Competition": 41,
        "Broker Relationship": 35,
        "Claim History Review": 33
    },
    
    "avg_override_amount": -2340,  # Underwriters typically reduce premium
    "override_variance": "±15%"    # Within acceptable range
}

# This data feeds back into model retraining
```

---

## 📊 Technical Innovations

### 1. **Apache Parquet Data Optimization**

```python
# Before: CSV Loading
import pandas as pd
df = pd.read_csv('data/synthetic_claims_data.csv')  
# Size: 60.3 MB | Load time: 2.1s | Git clone: slow

# After: Parquet Loading
df = pd.read_parquet('data/synthetic_claims_data.parquet')
# Size: 4.8 MB | Load time: 0.4s | Git clone: fast
# 💡 12× compression | 5× faster | Git-friendly
```

**Benefits:**
- **Version Control Friendly:** Smaller repository size, faster clones
- **Columnar Storage:** Only loads needed columns (memory efficient)
- **Type Safety:** Schema embedded in file (prevents type errors)
- **Compression:** Automatic Snappy compression

### 2. **KDPA §26 Artifact Scrubbing**

We manually removed enterprise-specific identifiers to comply with data protection regulations:

```python
# Removed enterprise artifacts:
removed_columns = [
    'Period',           # Internal accounting period codes
    'DR/CR No',         # Transaction reference numbers
    'Branch_Code_700',  # Specific company branch identifiers
    'Motor_Private',    # Internal product classification
]

# Generalized classifications:
cover_type_mapping = {
    'COMP': 'Comprehensive',      # Generic industry term
    'TP': 'Third Party',          # Generic industry term
    # Removed company-specific cover codes
}

# Result: Zero traceability to participating insurer
```

### 3. **Two-Stage ML Inference**

```python
# Stage 1: Risk Classification (XGBoost Classifier)
risk_tier = xgb_classifier.predict(features)
# Output: "Medium" (Low/Medium/High/Very High)

# Stage 2: Frequency Prediction (XGBoost Regressor)
claim_frequency = xgb_regressor.predict(features)
# Output: 0.15 (15% probability of claim)

# Stage 3: Premium Calculation
base_rate = sum_insured * claim_frequency * severity_factor
loadings = base_rate * (expense_ratio + profit_margin + safety_margin)
final_premium = base_rate + loadings

# Stage 4: GLM Cross-Validation
glm_premium = glm_model.predict(features)
variance = abs(final_premium - glm_premium) / glm_premium

if variance > 0.20:  # >20% difference
    trigger_manual_review()
```

### 4. **FastAPI Swagger Documentation**

Every API endpoint is auto-documented with interactive testing:

```
GET  /health                 # System health check
POST /api/v1/predict         # Generate quote
GET  /api/v1/models          # List available models
POST /api/v1/explain         # Get SHAP explanation
GET  /security/data-source   # Verify synthetic data usage
```

**Try it:** [http://localhost:8000/docs](http://localhost:8000/docs) after running `docker-compose up`

### 5. **Real-Time KPI Dashboard**

```
Portfolio Performance Metrics:
─────────────────────────────

Loss Ratio:           62.3% ▼  (Target: <65%)
Combined Ratio:       94.7% ▼  (Target: <100%)
Claim Frequency:      12.1% ▲  (3-month average)
Avg Premium:    KES 47,230 ▲  (15% YoY growth)

Risk Distribution:
  Low Risk:      43% ████████████████
  Medium Risk:   38% ██████████████
  High Risk:     15% ██████
  Very High:      4% ██
```

---

## 🔒 Regulatory Compliance

### Kenya Data Protection Act (2019) - Section 26

**§26(1):** *"A data subject has the right not to be subject to a decision based solely on automated processing..."*

**Our Implementation:**
- ✅ Every prediction passes through underwriter review interface
- ✅ Manual override capability with justification required
- ✅ Audit trail of all decisions

**§26(2):** *"A data subject has the right to... (b) express his or her point of view"*

**Our Implementation:**
- ✅ Policyholders can request quote review
- ✅ Underwriters can input customer context in override justification
- ✅ Appeals workflow documented in audit log

**§26(3):** *"The data controller shall implement suitable measures to safeguard the data subject's rights..."*

**Our Implementation:**
- ✅ Comprehensive audit trail (prediction ID, timestamp, decision)
- ✅ Data anonymization (synthetic data in public repo)
- ✅ Access controls (underwriter authentication required)

### Insurance Regulatory Authority (IRA) Compliance

- ✅ **Actuarial Sign-Off:** GLM validation backstop ensures traditional actuarial oversight
- ✅ **Rate Filing:** All premium factors explainable via SHAP (satisfies rate filing requirements)
- ✅ **Fair Pricing:** SHAP analysis prevents proxy discrimination (e.g., geographic redlining)

---

## 📈 Performance Benchmarks

### Model Comparison (Test Set: 2023-2024)

| Model | RMSE | Poisson Deviance | Gini Index | Temporal Stability (CV) |
|-------|------|------------------|------------|------------------------|
| **XGBoost (Primary)** | **1.2806** | **1.8104** | **0.3991** | **13.9%** ✓ |
| Random Forest | 1.2833 | 1.8156 | 0.3874 | 12.5% ✓ |
| MLP Regressor | 1.2901 | 1.8267 | 0.3512 | 18.3% ⚠️ |
| CANN | 1.2945 | 1.8389 | 0.3398 | 19.7% ⚠️ |
| **Poisson GLM** | 1.2974 | 1.8445 | 0.3082 | N/A (failed) ❌ |

**Key Findings:**
- **28% improvement** in discriminatory power (Gini: 0.3991 vs 0.3082)
- **Temporal stability** across COVID-19 disruption (CV = 13.9%)
- **Statistical significance:** Wilcoxon test p = .007, Cohen's d = 3.02 (very large effect)

### System Performance

```
Docker Deployment:
├── Build Time:        2m 34s (first time) / 15s (cached)
├── Startup Time:      18s (API) + 12s (Dashboard)
├── Memory Usage:      1.2 GB (API) + 800 MB (Dashboard)
├── Prediction Latency: 47ms (avg) | 120ms (p95)
└── Throughput:        ~2,100 quotes/min (single container)

Data Pipeline:
├── Parquet Load:      0.4s (vs 2.1s CSV)
├── Feature Eng:       0.12s (log transforms, encoding)
├── SHAP Calculation:  0.8s (100 samples) | 3.2s (full dataset)
└── Total Quote Time:  1.4s (end-to-end)
```

---

## 📚 API Documentation

### Example: Generate Quote

**Request:**
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "driver_age": 35,
    "driver_gender": "M",
    "vehicle_age": 5,
    "vehicle_make": "Toyota",
    "vehicle_body_type": "Sedan",
    "cover_type": "Comprehensive",
    "sum_insured": 2500000,
    "region": "Nairobi",
    "exposure": 1.0
  }'
```

**Response:**
```json
{
  "primary_prediction": {
    "model_name": "XGBoost",
    "predicted_frequency": 0.1523,
    "confidence_interval_lower": 0.1218,
    "confidence_interval_upper": 0.1828
  },
  "ensemble_predictions": [
    {
      "model_name": "XGBoost",
      "predicted_frequency": 0.1523
    },
    {
      "model_name": "RandomForest",
      "predicted_frequency": 0.1441
    },
    {
      "model_name": "GLM",
      "predicted_frequency": 0.1137
    }
  ],
  "recommended_premium": 45234.00,
  "risk_category": "Medium",
  "prediction_timestamp": "2026-03-25T14:30:00Z",
  "model_version": "1.0.0"
}
```

**Full API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 📁 Repository Structure

```
Motor-Pricing-Platform/
│
├── api/                              # FastAPI Backend ("The Brain")
│   ├── main.py                       # API entry point
│   ├── models/                       # Pydantic request/response schemas
│   ├── routes/                       # API endpoints
│   ├── services/                     # Business logic
│   │   ├── model_loader.py          # ML model loading
│   │   ├── predictor.py             # Prediction service
│   │   └── explainer.py             # SHAP explanation service
│   └── config.py                     # Configuration management
│
├── streamlit_app/                    # Streamlit Frontend ("The Face")
│   ├── app.py                        # Dashboard entry point
│   ├── pages/
│   │   ├── 01_Portfolio_Performance.py
│   │   ├── 02_Claims_Analysis.py
│   │   └── 03_Actuarial_Pricing_Engine.py  # HITL interface
│   └── components/                   # Reusable UI components
│
├── data/
│   ├── synthetic_claims_data.parquet # Synthetic data (KDPA compliant)
│   └── README.md                     # Data dictionary
│
├── models/                           # Trained ML models
│   ├── xgboost_classifier.pkl       # Risk tier classification
│   ├── xgboost_regressor.pkl        # Frequency prediction
│   ├── random_forest.pkl            # Ensemble validation
│   └── poisson_glm.pkl              # Actuarial benchmark
│
├── src/                              # Core ML pipeline
│   ├── data_preprocessing.py        # Feature engineering
│   ├── model_training.py            # Training scripts
│   ├── model_evaluation.py          # Statistical validation
│   └── shap_analysis.py             # Interpretability
│
├── scripts/                          # Utility scripts
│   ├── anonymize_data.py            # Data anonymization
│   ├── generate_synthetic_data.py   # Synthetic data creation
│   └── scan_for_pii.py              # PII detection
│
├── tests/                            # Unit tests
│   ├── test_api.py
│   ├── test_models.py
│   └── test_preprocessing.py
│
├── docs/                             # Documentation
│   ├── thesis.pdf                   # Full research thesis
│   ├── DOCKER_SETUP_GUIDE.md
│   ├── API_IMPLEMENTATION_GUIDE.md
│   ├── DATA_ANONYMIZATION_GUIDE.md
│   └── DEPLOYMENT_GUIDE.md
│
├── docker-compose.yml                # Multi-service orchestration
├── Dockerfile                        # Container definition
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Git exclusions
├── .dockerignore                     # Docker exclusions
└── README.md                         # This file
```

---

## 🎓 Research Background

### Academic Context

**Title:** *Comparative Evaluation of Machine Learning Models for Claim Frequency Prediction in Motor Insurance: Insights from the Kenyan Market*

**Student:** Chweya Valentine Muhonja (081005)  
**Supervisor:** Dr. Allan Omondi  
**Institution:** Strathmore University - Strathmore Institute of Mathematics  
**Programme:** Master of Science in Data Science and Analytics  
**Submission:** March 2026

### Research Questions Answered

**RQ1:** What are the key risk factors influencing claim frequency in Kenya?
- **Finding:** Cover type (35%), sum insured (21%), vehicle age (14%), driver age (12%)

**RQ2:** Which ML algorithms are most appropriate?
- **Finding:** XGBoost (Poisson objective) outperforms all alternatives

**RQ3:** How to train/validate models using Kenyan data?
- **Finding:** Temporal split (2020-2022 train / 2023-2024 test) + nested CV + domain expert validation

**RQ4:** How do ML models compare to traditional GLM?
- **Finding:** XGBoost achieves 28% improvement in Gini Index, maintains stability across COVID-19 disruption

### Methodology: CRISP-DM

```
1. Business Understanding  → Motor insurance pricing problem
2. Data Understanding      → EDA on 144,448 policy-periods
3. Data Preparation        → Anonymization, feature engineering
4. Modelling               → 6 algorithms (GLM, RF, XGBoost, MLP, CANN)
5. Evaluation              → Statistical tests, SHAP, temporal stability
6. Deployment              → HITL architecture, Docker, FastAPI
```

![1774561848647](image/README_UPDATED_PRODUCTION/1774561848647.png)

### Contributions to Knowledge

1. **First longitudinal ML study** on Kenyan motor insurance (2018-2024)
2. **COVID-19 temporal stability analysis** (concept drift quantification)
3. **KDPA-compliant HITL framework** (regulatory AI blueprint)
4. **Open-source synthetic dataset** (enables reproducible research)

---

## 📖 Citation

If you use this research, code, or synthetic dataset, please cite:

### APA Format
```
Muhonja, C. V. (2026). Comparative evaluation of machine learning models for claim frequency 
    prediction in motor insurance: Insights from the Kenyan market [Master's thesis, 
    Strathmore University]. Strathmore Institutional Repository.
```

### BibTeX
```bibtex
@mastersthesis{muhonja2026comparative,
  title     = {Comparative Evaluation of Machine Learning Models for Claim Frequency Prediction 
               in Motor Insurance: Insights from the Kenyan Market},
  author    = {Muhonja, Chweya Valentine},
  year      = {2026},
  month     = {March},
  school    = {Strathmore University},
  type      = {Master's thesis},
  address   = {Nairobi, Kenya},
  note      = {Supervisor: Dr. Allan Omondi}
}
```

---

## 📜 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

**Data License:**
- **Synthetic dataset:** CC BY 4.0 (freely usable with attribution)
- **Original anonymized data:** NOT publicly available (commercial sensitivity)

**Code License:**
- **Source code:** MIT License (open-source, commercial use allowed)

**Thesis Copyright:**
- Copyright held by Strathmore University (institutional policy)

---


## 🔗 Additional Resources

### External References
- [Kenya Data Protection Act (2019)](http://kenyalaw.org/kl/fileadmin/pdfdownloads/Acts/2019/TheDataProtectionAct_No24of2019.pdf)
- [Insurance Regulatory Authority (IRA)](https://www.ira.go.ke)
- [CRISP-DM Methodology](https://www.the-modeling-agency.com/crisp-dm.pdf)
- [SHAP Documentation](https://shap.readthedocs.io)

---

## 🎯 Roadmap

### Completed ✅
- [x] Comparative ML study (6 algorithms)
- [x] Statistical validation (Friedman, Wilcoxon)
- [x] SHAP interpretability framework
- [x] Docker containerization
- [x] FastAPI backend
- [x] Streamlit HITL dashboard
- [x] KDPA §26 compliance
- [x] Synthetic data generation
- [x] Thesis submission

### In Progress 🚧
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] Model monitoring dashboard
- [ ] A/B testing framework

### Future Enhancements 🔮
- [ ] Integration with real insurer CRM systems
- [ ] Telematics data incorporation (UBI)
- [ ] Multi-language support (Swahili, English)
- [ ] AutoML hyperparameter optimization
- [ ] Real-time model retraining pipeline

---

## 💬 Expert Validation & Feedback

As part of the empirical validation for this Master's research, practitioners and researchers are invited to test the dashboard and provide feedback via the structured questionnaire below:

👉 **[Provide Feedback via Google Form](https://forms.gle/RNjz6FCmp3ov3mYS6)**

Your feedback will be used to assess the model's alignment with actuarial intuition, the clarity of the SHAP explanations, and the overall usability of the Human-in-the-Loop workflow.

**⭐ If this project helps your research or business, please consider starring the repository!**

**Last Updated:** March 27, 2026  
**Version:** 2.0.0 

---

<div align="center">

**🚀 Built with passion for the future of African Insurtech 🚀**

[![Strathmore University](https://img.shields.io/badge/Strathmore-University-red.svg)](https://www.strathmore.edu)
[![Made in Kenya](https://img.shields.io/badge/Made_in-Kenya-green.svg)](https://www.kenya.go.ke)

</div>
