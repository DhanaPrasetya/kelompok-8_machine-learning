from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.neural_network import MLPRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "output"

train_path = DATA_DIR / "train_data.csv"
test_path = DATA_DIR / "test_data.csv"

# Load processed datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Separate features and target
X_train = train_df.drop(columns=["GPA"])
y_train = train_df["GPA"]

X_test = test_df.drop(columns=["GPA"])
y_test = test_df["GPA"]

# Generate and save the correlation matrix (on clean training features)
plt.figure(figsize=(14, 10))
corr_matrix = train_df.corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Matrix (Cleaned Training Set)")
plt.tight_layout()
corr_save_path = DATA_DIR / "correlation_matrix.png"
plt.savefig(corr_save_path, dpi=300)
plt.close()
print(f"Correlation matrix saved to: {corr_save_path}")

# Initialize and train the Neural Network (MLPRegressor) with early stopping
nn_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=15,
    random_state=42,
)

print("\nTraining Neural Network...")
nn_model.fit(X_train, y_train)
print(f"Training stopped at epoch: {nn_model.n_iter_}")

# Evaluate on the test set (matching all Table 8 metrics)
y_pred = nn_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Filter out exact 0.0 GPA rows to prevent division-by-zero explosion in MAPE
non_zero_mask = y_test != 0
mape = mean_absolute_percentage_error(y_test[non_zero_mask], y_pred[non_zero_mask]) * 100

pred_mean = np.mean(y_pred)
pred_std = np.std(y_pred)
actual_mean = np.mean(y_test)
actual_std = np.std(y_test)

print("-" * 55)
print("Neural Network Evaluation Results (Improved Pipeline):")
print(f"MSE                 : {mse:.4f}")
print(f"RMSE                : {rmse:.4f}")
print(f"MAE                 : {mae:.4f}")
print(f"R² Score            : {r2:.4f} ({r2 * 100:.2f}%)")
print(f"MAPE (non-zero GPA) : {mape:.2f}%")
print(f"Mean of predictions : {pred_mean:.4f} (Actual: {actual_mean:.4f})")
print(f"Std of predictions  : {pred_std:.4f} (Actual: {actual_std:.4f})")
print("-" * 55)

# Show sample predictions vs actual values
results_preview = pd.DataFrame({
    "Actual_GPA": np.round(y_test.values[:10], 4),
    "Predicted_GPA": np.round(y_pred[:10], 4),
    "Abs_Error": np.round(np.abs(y_test.values[:10] - y_pred[:10]), 4),
})
print("\nSample Predictions (First 10 rows):")
print(results_preview.to_string(index=False))

# Save the trained model
model_save_path = DATA_DIR / "nn_gpa_model.joblib"
joblib.dump(nn_model, model_save_path)
print(f"\nModel saved successfully to: {model_save_path}")