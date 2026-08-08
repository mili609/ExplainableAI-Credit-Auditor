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
# 2. Feature names after One-Hot Encoding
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
# 4. Select the same customer used by Loan Officer
# --------------------------------------------------

customer_index = 0

customer = X_test.iloc[customer_index]

customer_shap = shap_values[
    customer_index
]


# --------------------------------------------------
# 5. Make prediction
# --------------------------------------------------

prediction = model.predict(
    [X_test_processed[customer_index]]
)[0]

probability = model.predict_proba(
    [X_test_processed[customer_index]]
)[0][1]


# --------------------------------------------------
# 6. Create explanation table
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
# 7. Customer-friendly explanation
# --------------------------------------------------

print("\n======================================")
print("       CUSTOMER-FACING EXPLANATION")
print("======================================")

if prediction == 1:

    print("\nYour application was predicted as APPROVED.")

else:

    print("\nYour application was predicted as NOT APPROVED.")


print(
    f"\nThe model estimated a "
    f"{probability:.1%} probability of good credit risk."
)


print("\nThe model considered several factors in reaching this decision.")


# --------------------------------------------------
# 8. Explain top factors in simple language
# --------------------------------------------------

print("\n===== MAIN FACTORS =====")

for _, row in explanation.head(6).iterrows():

    feature = row["feature"]
    shap_value = row["shap_value"]

    if shap_value > 0:

        print(
            f"- {feature}: "
            f"this factor supported a better credit-risk prediction."
        )

    else:

        print(
            f"- {feature}: "
            f"this factor pushed the model toward a higher-risk prediction."
        )


# --------------------------------------------------
# 9. Customer improvement guidance
# --------------------------------------------------

if prediction == 0:

    print("\n===== POSSIBLE AREAS FOR IMPROVEMENT =====")

    print(
        "The following factors had a negative contribution "
        "to the model's prediction:"
    )

    negative_factors = explanation[
        explanation["shap_value"] < 0
    ].head(5)

    for _, row in negative_factors.iterrows():

        print(
            f"- {row['feature']}"
        )

    print(
        "\nThese are model-based explanations only. "
        "They should not be interpreted as a guarantee "
        "of future loan approval."
    )


# --------------------------------------------------
# 10. Save customer report
# --------------------------------------------------

os.makedirs(
    "outputs/reports",
    exist_ok=True
)

with open(
    "outputs/reports/customer_explanation.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "CUSTOMER-FACING EXPLANATION\n"
    )

    file.write(
        "============================\n\n"
    )

    if prediction == 1:

        file.write(
            "Application prediction: APPROVED\n"
        )

    else:

        file.write(
            "Application prediction: NOT APPROVED\n"
        )

    file.write(
        f"Good-risk probability: {probability:.2%}\n\n"
    )

    file.write(
        "Main factors:\n"
    )

    for _, row in explanation.head(6).iterrows():

        direction = (
            "supported the prediction"
            if row["shap_value"] > 0
            else "worked against the prediction"
        )

        file.write(
            f"- {row['feature']}: {direction}\n"
        )

    file.write(
        "\nImportant: this is a model-based explanation "
        "and does not guarantee real-world loan approval.\n"
    )


print(
    "\nCustomer explanation saved to:"
)

print(
    "outputs/reports/customer_explanation.txt"
)