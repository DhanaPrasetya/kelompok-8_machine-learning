from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / ".." / ".." / ".." / "dataset" / "raw_dataset.csv"

df = pd.read_csv(csv_path)

# Split 80:20 before any scaling or encoding to prevent data leakage.
# Using GradeClass for stratification ensures uniform GPA distribution across splits.
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["GradeClass"],
)

# Drop StudentID (irrelevant identifier) and GradeClass (target leakage)
drop_cols = ["StudentID", "GradeClass", "GPA"]

X_train = train_df.drop(columns=drop_cols)
y_train = train_df["GPA"].astype("float64")

X_test = test_df.drop(columns=drop_cols)
y_test = test_df["GPA"].astype("float64")

print(f"\nJumlah data latih (Train): {X_train.shape[0]} baris, {X_train.shape[1]} fitur awal")
print(f"Jumlah data uji (Test)   : {X_test.shape[0]} baris, {X_test.shape[1]} fitur awal")
print("-" * 60)

# Selective feature preprocessing via ColumnTransformer
continuous_cols = ["Age", "StudyTimeWeekly", "Absences"]
nominal_cols = ["Ethnicity"]
# Remaining columns (Gender, ParentalEducation, Tutoring, ParentalSupport,
# Extracurricular, Sports, Music, Volunteering) are binary or ordinal and pass through untouched.

preprocessor = ColumnTransformer(
    transformers=[
        ("num", MinMaxScaler(feature_range=(0, 1)), continuous_cols),
        ("nom", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), nominal_cols),
    ],
    remainder="passthrough",
    verbose_feature_names_out=False,
).set_output(transform="pandas")

# Fit strictly on X_train, then transform both X_train and X_test
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(f"Jumlah fitur setelah encoding & scaling: {X_train_processed.shape[1]} fitur")
print(f"Daftar fitur akhir: {list(X_train_processed.columns)}")
print("-" * 60)

# Combine processed features (X) and unscaled target (y)
train_processed = X_train_processed.assign(GPA=y_train.values)
test_processed = X_test_processed.assign(GPA=y_test.values)

output_dir = BASE_DIR / "output"
output_dir.mkdir(parents=True, exist_ok=True)

train_processed.to_csv(output_dir / "train_data.csv", index=False)
test_processed.to_csv(output_dir / "test_data.csv", index=False)
joblib.dump(preprocessor, output_dir / "preprocessor.joblib")

print("Training, testing datasets, and preprocessor saved successfully!")