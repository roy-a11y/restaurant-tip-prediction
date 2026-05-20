# 🍽️ Restaurant Tip Prediction — ML Project

A machine learning project that predicts restaurant tip amounts using **Linear Regression** and **Random Forest** models. Built with Python, scikit-learn, and seaborn's built-in `tips` dataset.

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
│   └── tip_distribution.png            # Tip amount distribution
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run This Project

### Prerequisites
- Python 3.10+ installed on your machine

### Step 1: Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/restaurant-tip-prediction.git
cd restaurant-tip-prediction
```

### Step 2: Create and activate a virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the project

**Option A — Run the Jupyter Notebook (recommended):**
```bash
jupyter notebook notebooks/tip_analysis_ml_project.ipynb
```
Or open the `.ipynb` file in VS Code and select the Python kernel from `venv`.

**Option B — Run the standalone Python script:**
```bash
python src/model_training.py
```
This prints all metrics to the terminal and saves plots to the `plots/` folder.

---

## 📊 Dataset Overview

The dataset is seaborn's built-in **`tips`** dataset — no external download needed.

| Feature     | Type        | Description                       |
|-------------|-------------|-----------------------------------|
| total_bill  | float       | Total bill amount ($)             |
| tip         | float       | Tip amount ($) — **target**       |
| sex         | categorical | Male / Female                     |
| smoker      | categorical | Yes / No                          |
| day         | categorical | Thur / Fri / Sat / Sun            |
| time        | categorical | Lunch / Dinner                    |
| size        | int         | Party size (number of people)     |

- **244 rows**, **7 columns**
- **Zero null values**, **zero duplicates**

---

## 🔍 Exploratory Data Analysis

### Tip Distribution
Tips follow a right-skewed distribution with a mean of approximately **$3.00**.

![Tip Distribution](plots/tip_distribution.png)

### Feature Correlation Heatmap
`total_bill` has the strongest correlation with `tip` (**0.68**), followed by `size` (**0.49**).

![Correlation Heatmap](plots/correlation_heatmap.png)

---

## 🤖 Models Trained

### 1. Linear Regression
A baseline model that assumes a linear relationship between features and tip.

### 2. Random Forest Regressor
An ensemble model using 100 decision trees (`n_estimators=100`, `max_depth=10`) to capture non-linear patterns.

**Feature engineering:** Categorical variables (`sex`, `smoker`, `day`, `time`) are one-hot encoded with `drop_first=True`.

**Train/Test split:** 80% training (195 samples), 20% testing (49 samples), `random_state=42`.

---

## 📈 Model Results

| Metric                   | Linear Regression | Random Forest |
|--------------------------|:-----------------:|:-------------:|
| Mean Absolute Error (MAE)| 0.6671            | 0.7678        |
| Mean Squared Error (MSE) | 0.7034            | 0.9406        |
| R² Score                 | **0.4373**        | 0.2475        |

### Linear Regression — Actual vs Predicted
![Linear Regression Results](plots/actual_vs_predicted.png)

### Random Forest — Actual vs Predicted
![Random Forest Results](plots/actual_vs_predicted_rf.png)

---

## 💡 Key Findings

1. **`total_bill`** is the strongest predictor of tip amount (correlation: 0.68)
2. **`size`** (party size) is the second most important feature
3. **Linear Regression outperformed Random Forest** on this small dataset (R² = 0.44 vs 0.25)
4. Day of the week and smoker status have minimal impact on tip amount
5. The R² of 0.44 means the model explains **44% of the variance** in tips — this is a learning exercise, not a production model

### Why is R² low?
Tipping behavior is inherently subjective — it depends heavily on service quality, personal mood, cultural norms, and other factors not captured in this dataset. With only 244 samples and 7 features, this is expected.

---

## 🔮 Potential Improvements

- Try **Gradient Boosting** (XGBoost, LightGBM) for better performance
- Engineer new features like `tip_percentage` and `bill_per_person`
- Hyperparameter tuning with `GridSearchCV`
- Collect a larger, more feature-rich dataset

---

## 🛠️ Tech Stack

| Tool           | Purpose                          |
|----------------|----------------------------------|
| Python 3.x     | Programming language             |
| pandas         | Data manipulation                |
| seaborn        | Dataset loading & visualizations |
| matplotlib     | Plotting                         |
| scikit-learn   | ML models & evaluation           |
| Jupyter        | Interactive notebook             |

---

## 📝 License

This project is for educational purposes. Feel free to fork and improve!
