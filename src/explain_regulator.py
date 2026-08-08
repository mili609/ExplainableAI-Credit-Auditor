import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
import pandas as pd
import shap

from preprocessing import prepare_data
from model import model


# --------------------------------------------------
# 1. Prepare data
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
# 2. Get feature names after One-Hot Encoding
# --------------------------------------------------

categorical_features = [
    "status",
    "credit_history",
    "purpose",
    "savings",
    "employment_duration",
    "personal_status_sex",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker"
]

numerical_features = [
    "duration",
    "amount",
    "installment_rate",
    "present_residence",
    "age",
    "number_credits",
    "people_liable"
]

encoder = preprocessor.named_transformers_["categorical"]

encoded_names = encoder.get_feature_names_out(
    categorical_features
)

feature_names = list(encoded_names) + numerical_features


# --------------------------------------------------
# 3. Create SHAP Tree Explainer
# --------------------------------------------------

print("\n===== CREATING SHAP EXPLAINER =====")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_test_processed
)

# Handle different SHAP versions
if isinstance(shap_values, list):
    shap_values = shap_values[1]

elif len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]


# --------------------------------------------------
# 4. Convert SHAP values to DataFrame
# --------------------------------------------------

shap_df = pd.DataFrame(
    shap_values,
    columns=feature_names
)


# --------------------------------------------------
# 5. Global Feature Importance
# --------------------------------------------------

global_importance = (
    shap_df.abs()
    .mean()
    .sort_values(ascending=False)
)

print("\n===== TOP GLOBAL FEATURES =====")

print(global_importance.head(15))


# --------------------------------------------------
# 6. Create output folders
# --------------------------------------------------

os.makedirs(
    "outputs/figures",
    exist_ok=True
)


# --------------------------------------------------
# 7. SHAP Bar Plot
# --------------------------------------------------

plt.figure(figsize=(10, 7))

global_importance.head(15).sort_values().plot(
    kind="barh"
)

plt.title(
    "Global Feature Importance using SHAP"
)

plt.xlabel(
    "Mean Absolute SHAP Value"
)

plt.tight_layout()

plt.savefig(
    "outputs/figures/shap_global_importance.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. SHAP Summary Plot
# --------------------------------------------------

plt.figure()

shap.summary_plot(
    shap_values,
    X_test_processed,
    feature_names=feature_names,
    show=False
)

plt.title(
    "SHAP Summary Plot"
)

plt.tight_layout()

plt.savefig(
    "outputs/figures/shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\n===== REGULATOR ANALYSIS COMPLETE =====")

print(
    "SHAP plots saved inside:"
)

print(
    "outputs/figures/"
)