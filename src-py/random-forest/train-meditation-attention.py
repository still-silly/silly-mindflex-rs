import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import csv
import sys
import joblib
import onnx
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import Int64TensorType
import cudf

# Argument check
if len(sys.argv) < 5:
    print('Usage: python train.py <category1.csv> <category2.csv> <model_name> <backend: cpu|gpu>')
    sys.exit(1)

cat1_path = sys.argv[1]
cat2_path = sys.argv[2]
model_name = sys.argv[3]
backend = sys.argv[4].lower()

# Define header for CSV processing
header = [
    "index", "strength", "attention", "meditation", "delta", "theta", "low_alpha", "high_alpha",
    "low_beta", "high_beta", "low_gamma", "high_gamma"
]

def load_csv(file_path, expected_header):
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        header = next(reader, None)

        if header != expected_header:
            raise ValueError(f"Header does not match the expected header. Found: {header}")

        filtered_rows = []
        for row in reader:
            if row[1] == "0":
                filtered_rows.append([int(value) for value in row[4:]])
            else:
                print("WARN: Throwing out sample for having non-perfect signal strength.", row)
        return filtered_rows

# Load data and assign categories
cat_1 = [row + [1] for row in load_csv(cat1_path, header)]
cat_2 = [row + [2] for row in load_csv(cat2_path, header)]

# Combine datasets
data = cat_1 + cat_2
df = pd.DataFrame(data, columns=[
    "delta", "theta", "low_alpha", "high_alpha",
    "low_beta", "high_beta", "low_gamma", "high_gamma", "category"
])

# Split data
X = df.drop(columns=["category"])
y = df["category"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Parameter grid
param_grid = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

# Select backend
if backend == 'gpu':
    from cuml.ensemble import RandomForestClassifier as cuRF
    from cuml.model_selection import GridSearchCV as cuGridSearchCV
    X_train = X_train.astype('float32')
    X_test = X_test.astype('float32')
    rf = cuRF(random_state=42, n_streams=1)
    grid_search = cuGridSearchCV(estimator=rf, param_grid=param_grid, cv=3, verbose=2, n_jobs=5)
else:
    from sklearn.ensemble import RandomForestClassifier as skRF
    from sklearn.model_selection import GridSearchCV as skGridSearchCV
    rf = skRF(random_state=42, n_jobs=-1)
    grid_search = skGridSearchCV(estimator=rf, param_grid=param_grid, cv=3, verbose=2, n_jobs=-1)

# Fit model
grid_search.fit(X_train, y_train)
best_clf = grid_search.best_estimator_
best_clf.fit(X_train, y_train)

# Evaluation
y_pred = best_clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(best_clf, model_name + ".pkl")
print("Model saved as " + model_name + ".pkl")

# Export to ONNX (only if backend is CPU/sklearn)
if backend == 'cpu':
    initial_type = [('int_input', Int64TensorType([None, X_train.shape[1]]))]
    onnx_model = convert_sklearn(best_clf, initial_types=initial_type)

    with open(model_name + ".onnx", "wb") as f:
        f.write(onnx_model.SerializeToString())

    print("Model also exported to ONNX format as " + model_name + ".onnx")
else:
    print("ONNX export skipped for GPU models.")
