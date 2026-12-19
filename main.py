import numpy as np
import pandas as pd

print("\n\n--------------------------------------------------------------")
print("Prepare our dataset")
print("--------------------------------------------------------------\n")
# Prepare our dataset

## Reproducible example
rng = np.random.default_rng(42)

## Generate 2,000 illustrative observations
n = 2000

data = pd.DataFrame({
    "rsi": rng.uniform(10, 90, n),
    "atr": rng.uniform(1, 5, n),
    "recent_return": rng.normal(0, 0.15, n),
    "ma_distance": rng.normal(0, 0.2, n)
})

## Create an illustrative relationship
score = (
    (data["rsi"] - 50) / 30
    + data["recent_return"] * 3
    + data["ma_distance"] * 2
)

## Create target labels
data["target"] = np.select(
    [
        score < -0.5,
        score > 0.5
    ],
    [
        0,  # Bearish
        2   # Bullish
    ],
    default=1  # Sideways
)

print(data.head())
print("\nClass distribution:")
print(data["target"].value_counts())

print("\n\n--------------------------------------------------------------")
print("Separate features and target")
print("--------------------------------------------------------------\n")


# Separate features and target

## Input features
X = data[
    [
        "rsi",
        "atr",
        "recent_return",
        "ma_distance"
    ]
]

## Target labels
y = data["target"]

print("Features:")
print(X.head())

print("\nTargets:")
print(y.head())

print("\n\n--------------------------------------------------------------")
print("Split the dataset")
print("--------------------------------------------------------------\n")


# Split the dataset

split_index = int(len(data) * 0.70)

## Earlier observations
X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

## Later observations
X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\n\n--------------------------------------------------------------")
print("Train our first model")
print("--------------------------------------------------------------\n")


# Train our first model

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Build the ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model
model.fit(X_train, y_train)

print("Model training completed!")

print("\n\n--------------------------------------------------------------")
print("Generate predictions")
print("--------------------------------------------------------------\n")

# Generate predictions

predictions = model.predict(X_test)

## Display some predictions
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
})

print(results.head(15))
print("\n\n--------------------------------------------------------------")
print("Evaluate the model")
print("--------------------------------------------------------------\n")

# Evaluate the model

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

## Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

## Detailed evaluation
print(
    classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "Bearish",
            "Sideways",
            "Bullish"
        ],
        zero_division=0
    )
)

## Confusion matrix
print(
    confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )
)
print("\n\n--------------------------------------------------------------")
print("Training and comparing three ML models")
print("--------------------------------------------------------------")

# Training and comparing three ML models

## Split the data

features = [
    "rsi",
    "atr",
    "recent_return",
    "ma_distance"
]

X = data[features]
y = data["target"]

split_index = int(len(data) * 0.70)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

## Import the algorithms
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=20,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42
    )
}

## Train and evaluate the models
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

for name, model in models.items():

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)
    balanced = balanced_accuracy_score(y_test, predictions)

    print(f"\n===== {name} =====")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Bearish", "Sideways", "Bullish"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# print("\n--------------------------------------------------------------\n")
# print("\n--------------------------------------------------------------\n")
# print("\n--------------------------------------------------------------\n")