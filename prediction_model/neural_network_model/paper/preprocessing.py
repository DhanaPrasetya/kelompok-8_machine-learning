from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / ".." / ".." / ".." / "dataset" / "raw_dataset.csv" # load dataset from the raw_dataset.csv file

df = pd.read_csv(csv_path)

# Splitting 80 : 20 directly on the DataFrame
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["GradeClass"],
)

# Splitting features and target variable
X_train = train_df.drop(columns=["GPA"]) # drop gpa column from the training dataset temporarily to separate features and target variable 
y_train = train_df["GPA"].astype("float64")

X_test = test_df.drop(columns=["GPA"])
y_test = test_df["GPA"].astype("float64")

print("\n"f"Jumlah data latih (Train): {X_train.shape[0]} baris, {X_train.shape[1]} fitur")
print(f"Jumlah data uji (Test)   : {X_test.shape[0]} baris, {X_test.shape[1]} fitur")
print("-" * 60)

# Normalize features and return DataFrames directly with minmax scaling (scikit-learn >= 1.2)
scaler = MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas")
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Combine features (X) and target (y)
train_processed = X_train_scaled.assign(GPA=y_train) # combine the scaled features and target variable for training dataset
test_processed = X_test_scaled.assign(GPA=y_test)

splitted_data_path = BASE_DIR / "output"

output_dir = Path(splitted_data_path)
output_dir.mkdir(parents=True, exist_ok=True)

train_processed.to_csv(output_dir / "train_data.csv", index=False)
test_processed.to_csv(output_dir / "test_data.csv", index=False)

print("Training and testing datasets saved successfully!")