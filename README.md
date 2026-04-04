# 🌾 AgriMind AI

An end-to-end AI-powered agriculture intelligence platform that predicts crop yield and provides smart, actionable recommendations to farmers using machine learning and data analytics.

---

## 📌 Overview

AgriMind AI is designed to help farmers, researchers, and agricultural planners make data-driven decisions. The system combines machine learning models with rule-based intelligence to:

* Predict crop yield
* Analyze agricultural datasets
* Provide smart farming advice
* Offer market insights and risk alerts

---

## 🚀 Features

### ✅ AI-Based Yield Prediction

* Uses **Random Forest** and **Gradient Boosting** models
* Ensemble prediction for higher accuracy

### 📊 Interactive Dashboard

* Dataset insights (records, crops, states, yield)
* Visualizations using Plotly

### 📂 Dataset Explorer

* Filter data by crop, state, irrigation, and year
* Download filtered dataset

### 💡 Smart Advice Engine

* Personalized recommendations based on:

  * Soil conditions (pH, nutrients)
  * Weather data (rainfall, temperature)
  * Farming inputs (fertilizer, pesticide)
* Suggests improvements to increase yield

### 📈 Market Intelligence

* MSP (Minimum Support Price) based suggestions
* Selling strategies

### 🌦️ Crisis & Alerts

* Detects risks like:

  * Drought
  * Excess rainfall
  * Soil issues

---

## 🧠 Tech Stack

### Frontend

* Streamlit
* Custom CSS (Dark theme UI)
* Plotly (Data Visualization)

### Backend & ML

* Python
* Pandas, NumPy
* Scikit-learn

  * RandomForestRegressor
  * GradientBoostingRegressor

---

## ⚙️ Installation

### 1️⃣ Clone the Repository

```
git clone https://github.com/your-username/agrimind-ai.git
cd agrimind-ai
```

### 2️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 3️⃣ Add Dataset

Place the file:

```
crop_yield_dataset.csv
```

in the project root directory.

### 4️⃣ Run the Application

```
streamlit run Agri.py
```

---

## 📁 Project Structure

```
AgriMind-AI/
│
├── Agri.py                      # Main Streamlit application
├── crop_yield_dataset.csv      # Dataset
├── requirements.txt            # Dependencies
└── README.md                   # Documentation
```

---

## 📊 Model Details

| Model             | Purpose               |
| ----------------- | --------------------- |
| Random Forest     | Base prediction model |
| Gradient Boosting | Improved accuracy     |
| Ensemble (50-50)  | Final prediction      |

### Metrics Used:

* R² Score
* Mean Absolute Error (MAE)

---

## 💡 Smart Recommendation Logic

The system uses rule-based logic to generate advice such as:

* Soil pH correction
* Fertilizer optimization
* Irrigation planning
* Pest management
* Yield gap analysis

---

## 📌 Future Improvements

* 🔗 Integrate real-time APIs (weather, soil data)
* 🤖 Add GenAI chatbot for farmer interaction
* 🌐 Convert to Flask/Django for production deployment
* 📱 Build mobile-friendly version (PWA)

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork the repository and submit a pull request.

---

## 📜 License

This project is for educational and research purposes.

---

## 👨‍💻 Author

**Anand Kumar**

---

## 🌟 Acknowledgements

* Scikit-learn
* Streamlit
* Plotly
* Open datasets for agriculture

---

## 🚀 Tagline

**"Predict. Optimize. Harvest."** 🌱
