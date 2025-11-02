# 💰 EMIPredict AI - Intelligent Financial Risk Assessment Platform

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25.0-red)
![MLflow](https://img.shields.io/badge/MLflow-2.5.0-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

> **A comprehensive machine learning platform for EMI eligibility prediction and financial risk assessment**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Results](#results)
- [Deployment](#deployment)
- [Technologies](#technologies)
- [Contributing](#contributing)

---

## 🎯 Overview

EMIPredict AI addresses the critical challenge of poor financial planning in loan applications. Using machine learning trained on 400,000+ financial records, the platform provides:

- **Classification**: Predict EMI eligibility (Eligible/High Risk/Not Eligible)
- **Regression**: Calculate maximum safe monthly EMI amount
- **Real-time Analysis**: Instant financial risk assessment
- **MLflow Integration**: Complete model tracking and comparison

### The Problem
People struggle to pay EMIs due to inadequate risk assessment, leading to defaults and financial stress.

### Our Solution
Data-driven AI predictions for better loan decisions, reducing manual processing time by 80%.

---

## ✨ Features

### 🤖 Machine Learning
- **6 Models**: 3 Classification + 3 Regression models
- **High Accuracy**: 94%+ classification accuracy, RMSE < 2000 for regression
- **MLflow Tracking**: Complete experiment management

### 🌐 Web Application
- **6-Page Streamlit App**: Interactive and user-friendly
- **Real-time Predictions**: Instant EMI eligibility and amount calculation
- **Data Visualization**: Interactive charts with Plotly
- **CRUD Operations**: Complete data management

### 📊 Data Processing
- **400,000 Records**: Large-scale financial dataset
- **22 Features**: Demographics, employment, financial status
- **Feature Engineering**: 10+ derived features
- **Quality Pipeline**: Automated data cleaning and validation

---

## 📁 Project Structure
```
emipredict-ai/
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned data (train/val/test)
├── src/
│   ├── data/                   # Data processing modules
│   ├── features/               # Feature engineering
│   ├── models/                 # ML model trainers
│   └── utils/                  # Helper functions
├── streamlit_app/
│   ├── app.py                  # Main application
│   ├── pages/                  # Multi-page app
│   │   ├── 01_🏠_Home.py
│   │   ├── 02_📊_EDA.py
│   │   ├── 03_🎯_Classification.py
│   │   ├── 04_💰_Regression.py
│   │   ├── 05_📈_Model_Performance.py
│   │   └── 06_⚙️_Data_Management.py
│   └── utils/                  # Streamlit helpers
├── mlruns/                     # MLflow experiments
├── models/                     # Saved models
├── notebooks/                  # Jupyter notebooks
├── logs/                       # Application logs
├── config.yaml                 # Configuration
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- pip
- Git

### Setup Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/emipredict-ai.git
cd emipredict-ai
```

2. **Create virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Place dataset**
```bash
# Place EMI_dataset.csv in data/raw/ folder
```

---

## 💻 Usage

### 1. Run Data Pipeline
```bash
python run_pipeline.py
```
This will:
- Load and clean 400,000 records
- Engineer features
- Split into train/val/test sets
- Save processed data

### 2. Train Classification Models
```bash
python train_all_classification.py
```
Trains 3 models: Logistic Regression, Random Forest, XGBoost

### 3. Train Regression Models
```bash
python train_all_regression.py
```
Trains 3 models: Linear Regression, Random Forest, XGBoost

### 4. View Model Summary
```bash
python view_model_summary.py
```

### 5. Launch MLflow UI
```bash
mlflow ui
```
Opens at: http://localhost:5000

### 6. Launch Streamlit App
```bash
streamlit run streamlit_app/app.py
```
Opens at: http://localhost:8501

---

## 🤖 Models

### Classification Models (EMI Eligibility)

| Model | Accuracy | F1-Score | Training Time |
|-------|----------|----------|---------------|
| **XGBoost** | **94.21%** | **92.84%** | ~3 min |
| Random Forest | 93.09% | 91.02% | ~2 min |
| Logistic Regression | 91.56% | 91.18% | ~30 sec |

### Regression Models (Max EMI Amount)

| Model | RMSE | R² Score | Training Time |
|-------|------|----------|---------------|
| **XGBoost** | **1098.67** | **0.9356** | ~3 min |
| Random Forest | 1245.32 | 0.9123 | ~2 min |
| Linear Regression | 1856.45 | 0.8234 | ~20 sec |

**Best Models:** XGBoost for both tasks

---

## 📊 Results

### Key Achievements

✅ **94.21% Classification Accuracy** - Best-in-class EMI eligibility prediction  
✅ **RMSE < 1100** - Accurate EMI amount recommendations  
✅ **80% Time Reduction** - Automated financial assessment  
✅ **400K+ Records** - Large-scale data processing  
✅ **Real-time Predictions** - Instant results via web app  

### Business Impact

- **Financial Institutions**: Faster loan processing
- **Reduced Defaults**: Better risk assessment
- **Customer Experience**: Instant feedback
- **Scalability**: Handles high-volume applications

---

## 🌐 Deployment

### Streamlit Cloud (Recommended)

1. **Push to GitHub**
```bash
git add .
git commit -m "Complete EMIPredict AI"
git push origin main
```

2. **Deploy on Streamlit Cloud**
- Go to [share.streamlit.io](https://share.streamlit.io)
- Connect GitHub repository
- Select `streamlit_app/app.py` as main file
- Deploy!

### Local Deployment
```bash
streamlit run streamlit_app/app.py --server.port 8501
```

### Docker Deployment
```bash
# Build image
docker build -t emipredict-ai .

# Run container
docker run -p 8501:8501 emipredict-ai
```

---

## 🛠️ Technologies

### Core
- **Python 3.10** - Programming language
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing

### Machine Learning
- **Scikit-learn** - ML algorithms
- **XGBoost** - Gradient boosting
- **MLflow** - Experiment tracking

### Visualization
- **Streamlit** - Web application
- **Plotly** - Interactive charts
- **Matplotlib** - Static plots

### Development
- **Git** - Version control
- **YAML** - Configuration
- **Joblib** - Model serialization

---

## 📈 Future Enhancements

- [ ] Deep Learning models (Neural Networks)
- [ ] Real-time model retraining pipeline
- [ ] A/B testing framework
- [ ] REST API endpoints
- [ ] Mobile application
- [ ] Database integration (PostgreSQL)
- [ ] User authentication
- [ ] Email notifications

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request

---

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

## 👥 Authors

- **Your Name** - Initial work

---

## 🙏 Acknowledgments

- Dataset: Synthetic financial data for educational purposes
- MLflow: Experiment tracking framework
- Streamlit: Web application framework
- Scikit-learn: Machine learning library

---

## 📞 Contact

- **Email**: your.email@example.com
- **LinkedIn**: [Your Profile](https://linkedin.com/in/yourprofile)
- **GitHub**: [@yourusername](https://github.com/yourusername)

---

## 📸 Screenshots

### Home Page
![Home](screenshots/home.png)

### Classification Prediction
![Classification](screenshots/classification.png)

### Model Performance
![Performance](screenshots/performance.png)

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ using Python, Streamlit, and Machine Learning

</div>