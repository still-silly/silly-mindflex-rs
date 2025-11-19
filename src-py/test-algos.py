from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import csv
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV

# Define header for CSV processing
header = [
    "index", "strength", "attention", "meditation", "delta", "theta", "low_alpha", "high_alpha",
    "low_beta", "high_beta", "low_gamma", "high_gamma"
]

if len(sys.argv) < 3:
    print('Not enough arguments passed! Please pass two arguments: first category file and second category file')
    sys.exit(1)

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
cat_1 = [row + [1] for row in load_csv(sys.argv[1], header)]
cat_2 = [row + [2] for row in load_csv(sys.argv[2], header)]

# Combine datasets
data = cat_1 + cat_2
df = pd.DataFrame(data, columns=["delta", "theta", "low_alpha", "high_alpha", "low_beta", "high_beta", "low_gamma", "high_gamma", "category"])

# Split data into training and testing sets
X = df.drop(columns=["category"])
y = df["category"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define classifiers and their parameter grids
models = [
    {
        'name': 'RandomForest',
        'pipeline': Pipeline([
            ('clf', RandomForestClassifier(random_state=42))
        ]),
        'params': {
            'clf__n_estimators': [100, 200],
            'clf__max_depth': [None, 10, 20],
            'clf__min_samples_split': [2, 5],
            'clf__min_samples_leaf': [1, 2],
            'clf__bootstrap': [True, False]
        }
    },
    {
        'name': 'SVC',
        'pipeline': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(probability=True))
        ]),
        'params': {
            'clf__C': [0.1, 1, 10],
            'clf__kernel': ['linear', 'rbf'],
            'clf__gamma': ['scale', 'auto']
        }
    },
    {
        'name': 'KNN',
        'pipeline': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', KNeighborsClassifier())
        ]),
        'params': {
            'clf__n_neighbors': [3, 5, 7],
            'clf__weights': ['uniform', 'distance'],
            'clf__metric': ['euclidean', 'manhattan']
        }
    }
]

# Run GridSearchCV for each model
best_model = None
best_score = 0
best_params = None
best_name = None

for model in models:
    print(f"\nRunning GridSearchCV for {model['name']}...")
    grid = GridSearchCV(model['pipeline'], model['params'], cv=3, verbose=2, n_jobs=-1)
    grid.fit(X_train, y_train)

    score = grid.best_score_
    print(f"{model['name']} Best CV Score: {score:.4f}")
    print(f"Best Params: {grid.best_params_}")
    
    if score > best_score:
        best_score = score
        best_model = grid.best_estimator_
        best_params = grid.best_params_
        best_name = model['name']

# Train the best model on full training set
best_model.fit(X_train, y_train)
joblib.dump(best_model, f"{best_name.lower()}_best_model.pkl")
print(f"Best model ({best_name}) saved as {best_name.lower()}_best_model.pkl")

# Evaluate
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Final Accuracy with {best_name}: {accuracy:.2f}")
print(classification_report(y_test, y_pred))

# Feature importance only for tree-based models
if best_name == "RandomForest":
    importances = pd.Series(best_model.named_steps['clf'].feature_importances_, index=X.columns)
    importances.sort_values().plot(kind='barh', title='Feature Importance')
    plt.tight_layout()
    plt.show()
