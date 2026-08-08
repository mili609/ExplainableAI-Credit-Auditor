import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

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
# 2. Get encoded feature names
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
# 3. Create SHAP explainer
# --------------------------------------------------

print("\n===== CREATING LOCAL SHAP EXPLANATION =====")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    X_test_processed
)


# Handle SHAP version differences

if isinstance(shap_values, list):

    shap_values = shap_values[1]

elif len(shap_values.shape) == 3:

    shap_values = shap_values[:, :, 1]


# --------------------------------------------------
# 4. Select one customer/application
# --------------------------------------------------

customer_index = 0

customer_original = X_test.iloc[customer_index]

customer_processed = X_test_processed[
    customer_index
]


# --------------------------------------------------
# 5. Make prediction
# --------------------------------------------------

prediction = model.predict(
    [customer_processed]
)[0]

probability = model.predict_proba(
    [customer_processed]
)[0][1]


# --------------------------------------------------
# 6. Get local SHAP values
# --------------------------------------------------

customer_shap = shap_values[
    customer_index
]


# --------------------------------------------------
# 7. Create explanation table
# --------------------------------------------------

explanation = pd.DataFrame({
    "feature": feature_names,
    "shap_value": customer_shap
})


explanation["absolute_shap"] = (
    explanation["shap_value"].abs()
)


explanation = explanation.sort_values(
    "absolute_shap",
    ascending=False
)


# --------------------------------------------------
# 8. Display customer information
# --------------------------------------------------

print("\n===== CUSTOMER INFORMATION =====")

print(
    customer_original.to_string()
)


# --------------------------------------------------
# 9. Display prediction
# --------------------------------------------------

print("\n===== LOAN DECISION =====")

if prediction == 1:

    print("Decision: APPROVED / GOOD CREDIT RISK")

else:

    print("Decision: REJECTED / BAD CREDIT RISK")


print(
    f"Probability of Good Credit Risk: "
    f"{probability:.2%}"
)


# --------------------------------------------------
# 10. Display top factors
# --------------------------------------------------

print("\n===== TOP FACTORS IN THIS DECISION =====")

for _, row in explanation.head(10).iterrows():

    feature = row["feature"]
    shap_value = row["shap_value"]

    if shap_value > 0:

        direction = "supports GOOD credit prediction"

    else:

        direction = "supports BAD credit prediction"

    print(
        f"{feature}: "
        f"SHAP={shap_value:.4f} "
        f"→ {direction}"
    )


# --------------------------------------------------
# 11. Save explanation
# --------------------------------------------------

os.makedirs(
    "outputs/reports",
    exist_ok=True
)

explanation.to_csv(
    "outputs/reports/loan_officer_shap.csv",
    index=False
)


# --------------------------------------------------
# 12. Final message
# --------------------------------------------------

print("\n===== LOAN OFFICER ANALYSIS COMPLETE =====")

print(
    "Detailed explanation saved to:"
)

print(
    "outputs/reports/loan_officer_shap.csv"
)