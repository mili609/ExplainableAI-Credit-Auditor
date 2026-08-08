import sys
import os

# Allow importing files from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import prepare_data

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. Prepare the data
# --------------------------------------------------

(
    X_train,
    X_test,
    y_train,
    y_test,
    X_train_processed,
    X_test_processed,
    preprocessor
) = prepare_data()


# --------------------------------------------------
# 2. Create Random Forest model
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)


# --------------------------------------------------
# 3. Train the model
# --------------------------------------------------

print("\n===== TRAINING RANDOM FOREST =====")

model.fit(
    X_train_processed,
    y_train
)

print("Model training completed!")


# --------------------------------------------------
# 4. Make predictions
# --------------------------------------------------

y_pred = model.predict(X_test_processed)

y_probability = model.predict_proba(X_test_processed)[:, 1]


# --------------------------------------------------
# 5. Evaluate the model
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n===== MODEL PERFORMANCE =====")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")


# --------------------------------------------------
# 7. Confusion Matrix
# --------------------------------------------------

print("\n===== CONFUSION MATRIX =====")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)


# --------------------------------------------------
# 8. Classification Report
# --------------------------------------------------

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Bad Credit Risk",
            "Good Credit Risk"
        ],
        zero_division=0
    )
)