# 🧠 FETALGUARD

### *A Multimodal Generative AI Framework for Fetal Growth Monitoring and Clinical Risk Prediction*

---

## 🚀 Overview

FETALGUARD is an AI-driven system designed to monitor fetal growth and predict clinical risks using multimodal medical data. It integrates ultrasound images, maternal clinical parameters, and temporal fetal growth sequences to provide early risk detection, forecasting, and explainable clinical insights.

The system leverages deep learning, transformer-based temporal modeling, and generative AI to enhance prenatal healthcare and support clinical decision-making.

---

## 🎯 Key Features

* Multimodal learning (Image + Clinical + Time-series)
* Fetal risk prediction (Low / Medium / High)
* Growth anomaly detection using TimeVAE
* Future fetal growth forecasting
* Explainable AI-based clinical insights
* Automated report generation (LLM-ready)

---

## 🏗️ System Architecture

1. Data Acquisition (Ultrasound + Clinical Data)
2. Preprocessing & Feature Engineering
3. Multimodal Fusion (CNN + Tabular + Sequence)
4. Temporal Modeling (Transformer)
5. TimeVAE (Growth Pattern Learning & Anomaly Detection)
6. Forecasting Module (Future Growth Prediction)
7. Risk Classification
8. Clinical Insight Generation

---

## 📂 Project Structure

```
FETALGUARD/
│── datasets/
│── multimodal.py
│── timevae.py
│── forecasting.py
│── risk_prediction.py
│── data_pipeline.py
│── train.py
│── inference.py
│── utils/
│── outputs/
│── README.md
```

---

## 🧪 Technologies Used

* Python
* PyTorch & Torchvision
* ResNet-18 (CNN)
* Transformer Encoder
* Variational Autoencoder (TimeVAE)
* NumPy, Pandas
* PIL / OpenCV
* Matplotlib

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/fetalguard.git
cd fetalguard
pip install -r requirements.txt
```

---

## ▶️ Usage

### 1. Train the Model

```bash
python train.py
```

### 2. Run Inference

```bash
python inference.py
```

---

## 📊 Inputs

* Ultrasound Images
* Maternal Clinical Data (Age, BMI, BP, Hemoglobin, etc.)
* Fetal Growth Time-Series

---

## 📈 Outputs

* Risk Classification: Low / Medium / High
* Fetal Growth Forecast
* Anomaly Detection (Deviation Score)
* Clinical Insights & Recommendations

---

## 🧠 Modules

* **Multimodal Fusion** → Combines all data sources
* **Transformer** → Learns temporal growth patterns
* **TimeVAE** → Detects abnormal growth
* **Forecasting** → Predicts future development
* **Risk Model** → Final classification

---

## 📌 Results

* Accurate fetal risk prediction
* Early detection of growth abnormalities
* Stable temporal modeling
* Clinically interpretable outputs

---

## 🔮 Future Scope

* Real hospital dataset integration
* Real-time monitoring system
* Mobile & cloud deployment
* Explainability enhancements (Grad-CAM, SHAP)

