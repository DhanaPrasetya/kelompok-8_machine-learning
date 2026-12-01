from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
)

# Paths matching your preprocessing script structure
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

train_path = DATA_DIR / "train_data.csv"
test_path = DATA_DIR / "test_data.csv"

# Load processed datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Separate features (keeping all columns including StudentID and GradeClass as requested) and target
X_train = train_df.drop(columns=["GPA"])
y_train = train_df["GPA"]

X_test = test_df.drop(columns=["GPA"])
y_test = test_df["GPA"]

# 1. Generate and save the correlation matrix
plt.figure(figsize=(14, 10))
corr_matrix = train_df.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Matrix (Training Set)")
plt.tight_layout()
corr_save_path = DATA_DIR / "correlation_matrix.png"
plt.savefig(corr_save_path, dpi=300)
plt.close()
print(f"Correlation matrix saved to: {corr_save_path}")

# 2. Initialize and train the Neural Network (MLPRegressor)
nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    early_stopping=True,  
    max_iter=500,
    random_state=42,
)

print("Training Neural Network...")
nn_model.fit(X_train, y_train)

# Training stopping status
if nn_model.n_iter_ < nn_model.max_iter:
    print(f"Training stopped early (converged) at epoch: {nn_model.n_iter_} / {nn_model.max_iter}")
else:
    print(f"Training reached maximum limit and stopped at epoch: {nn_model.n_iter_} / {nn_model.max_iter}")

# 3. Evaluate on the test set
y_pred = nn_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mape = mean_absolute_percentage_error(y_test, y_pred) * 100  # Expressed in percentage
r2 = r2_score(y_test, y_pred)

pred_mean = np.mean(y_pred)
pred_std = np.std(y_pred)

print("-" * 50)
print("Neural Network Evaluation Results:")
print(f"MAE                : {mae:.4f}")
print(f"MSE                : {mse:.4f}")
print(f"RMSE               : {rmse:.4f}")
print(f"MAPE               : {mape:.2f}%")
print(f"R²                 : {r2:.4f}")
print(f"Mean of Prediction : {pred_mean:.4f}")
print(f"Std of Prediction  : {pred_std:.4f}")
print("-" * 50)

# Show sample predictions vs actual values
results_preview = pd.DataFrame({
    "Actual_GPA": y_test.values[:10],
    "Predicted_GPA": np.round(y_pred[:10], 4)
})
print("\nSample Predictions (First 10 rows):")
print(results_preview.to_string(index=False))

# 4. Save the trained model
model_save_path = MODEL_DIR / "nn_gpa_model.joblib"
joblib.dump(nn_model, model_save_path)
print(f"\nModel saved successfully to: {model_save_path}")