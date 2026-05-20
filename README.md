# 🍽️ Restaurant Tip Prediction — ML Project

A machine learning project that predicts restaurant tips using Linear Regression and Random Forest models. Built with Python, scikit-learn, and seaborn's built-in `tips` dataset.

---

## 📁 Project Structure

```
restaurant-tip-prediction/
│
├── data/
│   └── tips.csv                        # Exported copy of the dataset
│
├── notebooks/
│   └── tip_analysis_ml_project.ipynb   # Main analysis notebook
│
├── src/
│   └── model_training.py               # Standalone training script
│
├── plots/
│   ├── actual_vs_predicted.png         # Linear Regression results
│   ├── actual_vs_predicted_rf.png      # Random Forest results
│   ├── correlation_heatmap.png         # Feature correlation matrix
│   └── tip_distribution.png           # Tip amount distribution
│
├── venv/                               # Virtual environment (gitignored)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/restaurant-tip-prediction.git
cd restaurant-tip-prediction
```

### 2. Create & activate virtual environment

```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook notebooks/tip_analysis_ml_project.ipynb
```

Or open in VS Code and select the `venv` kernel.

---

## 📊 What This Project Does

1. **Exploratory Data Analysis (EDA)** — distribution plots, correlation heatmap, group-by analysis  
2. **Feature Engineering** — one-hot encoding of categorical variables (`sex`, `smoker`, `day`, `time`)  
3. **Linear Regression** — baseline model (R² ≈ 0.44)  
4. **Random Forest Regressor** — improved model (R² ≈ 0.65+)  
5. **Model Comparison** — side-by-side metrics (MAE, MSE, R²)  
6. **Visualizations** — saved to `plots/` directory  

---

## 📈 Model Performance

| Model              | MAE   | MSE   | R² Score |
|--------------------|-------|-------|----------|
| Linear Regression  | ~0.75 | ~1.06 | ~0.44    |
| Random Forest      | ~0.56 | ~0.62 | ~0.65    |

> **Note:** The Linear Regression R² of 0.44 means the model explains only 44% of the variance in tips. The Random Forest significantly improves this. These are approximate values — actual results depend on the train/test split.

---

## 🛠️ Tech Stack

- **Python 3.x**
- **pandas** — data manipulation  
- **seaborn** — dataset loading & visualizations  
- **matplotlib** — plotting  
- **scikit-learn** — ML models & evaluation  
- **Jupyter** — interactive notebook  

---

## 📝 License

This project is for educational purposes. Feel free to fork and improve.
