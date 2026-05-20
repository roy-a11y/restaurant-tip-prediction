"""
model_training.py — Standalone script for training tip prediction models.

This is a .py version of the notebook logic, useful for:
  - Running training from the command line
  - Integrating into a pipeline
  - Quick experimentation without Jupyter

Usage:
    python src/model_training.py
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# ──────────────────────────────────────────────
# 1. Load Dataset
# ──────────────────────────────────────────────
print("Loading dataset...")
df = sns.load_dataset('tips')

# Save a copy to data/ for reference
os.makedirs('data', exist_ok=True)
df.to_csv('data/tips.csv', index=False)
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}\n")

# ──────────────────────────────────────────────
# 2. Feature Engineering
# ──────────────────────────────────────────────
print("Encoding categorical features...")
df_encoded = pd.get_dummies(df, columns=['sex', 'smoker', 'day', 'time'], drop_first=True)

X = df_encoded.drop('tip', axis=1)
y = df_encoded['tip']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}\n")

# ──────────────────────────────────────────────
# 3. Train Linear Regression
# ──────────────────────────────────────────────
print("=" * 50)
print("Training Linear Regression...")
print("=" * 50)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_preds)
lr_mse = mean_squared_error(y_test, lr_preds)
lr_r2 = r2_score(y_test, lr_preds)

print(f"  MAE:  {lr_mae:.4f}")
print(f"  MSE:  {lr_mse:.4f}")
print(f"  R²:   {lr_r2:.4f}\n")

# ──────────────────────────────────────────────
# 4. Train Random Forest
# ──────────────────────────────────────────────
print("=" * 50)
print("Training Random Forest Regressor...")
print("=" * 50)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_preds)
rf_mse = mean_squared_error(y_test, rf_preds)
rf_r2 = r2_score(y_test, rf_preds)

print(f"  MAE:  {rf_mae:.4f}")
print(f"  MSE:  {rf_mse:.4f}")
print(f"  R²:   {rf_r2:.4f}\n")

# ──────────────────────────────────────────────
# 5. Model Comparison
# ──────────────────────────────────────────────
print("=" * 50)
print("Model Comparison")
print("=" * 50)
comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest'],
    'MAE': [lr_mae, rf_mae],
    'MSE': [lr_mse, rf_mse],
    'R² Score': [lr_r2, rf_r2]
})
print(comparison.to_string(index=False))
print()

# ──────────────────────────────────────────────
# 6. Save Plots
# ──────────────────────────────────────────────
os.makedirs('plots', exist_ok=True)

# Linear Regression — Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, lr_preds, alpha=0.6, color='steelblue', edgecolors='k', linewidth=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Tips ($)')
plt.ylabel('Predicted Tips ($)')
plt.title(f'Linear Regression — Actual vs Predicted (R² = {lr_r2:.2f})')
plt.tight_layout()
plt.savefig('plots/actual_vs_predicted.png', dpi=150)
plt.close()
print("Saved: plots/actual_vs_predicted.png")

# Random Forest — Actual vs Predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, rf_preds, alpha=0.6, color='forestgreen', edgecolors='k', linewidth=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Tips ($)')
plt.ylabel('Predicted Tips ($)')
plt.title(f'Random Forest — Actual vs Predicted (R² = {rf_r2:.2f})')
plt.tight_layout()
plt.savefig('plots/actual_vs_predicted_rf.png', dpi=150)
plt.close()
print("Saved: plots/actual_vs_predicted_rf.png")

print("\nDone! All models trained and plots saved.")
