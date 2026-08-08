import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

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
# 2. Select the same customer
# --------------------------------------------------

customer_index = 0

customer = X_test.iloc[[customer_index]].copy()

customer_processed = X_test_processed[customer_index].reshape(1, -1)


# --------------------------------------------------
# 3. Current prediction
# --------------------------------------------------

current_prediction = model.predict(
    customer_processed
)[0]

current_probability = model.predict_proba(
    customer_processed
)[0][1]


print("\n======================================")
print("       COUNTERFACTUAL ANALYSIS")
print("======================================")


print("\n===== CURRENT APPLICATION =====")

print(
    f"Current prediction: "
    f"{'APPROVED / GOOD RISK' if current_prediction == 1 else 'REJECTED / BAD RISK'}"
)

print(
    f"Current probability of good risk: "
    f"{current_probability:.2%}"
)


# --------------------------------------------------
# 4. Search for a counterfactual
# --------------------------------------------------

# We test realistic numeric variables.
numeric_features = [
    "duration",
    "amount",
    "installment_rate",
    "present_residence",
    "age",
    "number_credits",
    "people_liable"
]


counterfactual_found = False


# Different percentage changes to test
percentage_changes = [
    -0.50,
    -0.40,
    -0.30,
    -0.20,
    -0.10,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50
]


for feature in numeric_features:

    original_value = float(
        customer.iloc[0][feature]
    )

    for change in percentage_changes:

        candidate = customer.copy()

        new_value = (
            original_value
            *
            (1 + change)
        )

        # Avoid impossible negative values
        new_value = max(
            1,
            round(new_value)
        )

        candidate.loc[
            candidate.index[0],
            feature
        ] = new_value


        # Transform candidate
        candidate_processed = (
            preprocessor.transform(candidate)
        )


        # Prediction
        candidate_prediction = model.predict(
            candidate_processed
        )[0]


        candidate_probability = model.predict_proba(
            candidate_processed
        )[0][1]


        # Check if prediction changed
        if (
            current_prediction == 0
            and candidate_prediction == 1
        ):

            print("\n===== COUNTERFACTUAL FOUND =====")

            print(
                f"Feature changed: {feature}"
            )

            print(
                f"Original value: {original_value}"
            )

            print(
                f"Counterfactual value: {new_value}"
            )

            print(
                f"Change: {change:+.0%}"
            )

            print(
                f"\nOriginal prediction: REJECTED"
            )

            print(
                f"New prediction: APPROVED / GOOD RISK"
            )

            print(
                f"New probability of good risk: "
                f"{candidate_probability:.2%}"
            )

            print(
                "\nIMPORTANT:"
            )

            print(
                "This is a model-based counterfactual."
            )

            print(
                "It does NOT guarantee real-world loan approval."
            )


            counterfactual_found = True

            break


    if counterfactual_found:
        break


# --------------------------------------------------
# 5. If no counterfactual found
# --------------------------------------------------

if not counterfactual_found:

    print(
        "\nNo counterfactual was found "
        "within the tested range."
    )

    print(
        "This means the model did not change "
        "its prediction for the tested single-feature changes."
    )


# --------------------------------------------------
# 6. Save report
# --------------------------------------------------

os.makedirs(
    "outputs/reports",
    exist_ok=True
)


with open(
    "outputs/reports/counterfactual.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "COUNTERFACTUAL EXPLANATION\n"
    )

    file.write(
        "==========================\n\n"
    )

    file.write(
        f"Original prediction: "
        f"{'APPROVED' if current_prediction == 1 else 'REJECTED'}\n"
    )

    file.write(
        f"Original good-risk probability: "
        f"{current_probability:.2%}\n\n"
    )

    if counterfactual_found:

        file.write(
            "A counterfactual was found.\n"
        )

        file.write(
            f"Feature: {feature}\n"
        )

        file.write(
            f"Original value: {original_value}\n"
        )

        file.write(
            f"Counterfactual value: {new_value}\n"
        )

        file.write(
            f"New good-risk probability: "
            f"{candidate_probability:.2%}\n"
        )

        file.write(
            "\nThis is a model-based counterfactual "
            "and does not guarantee real-world approval.\n"
        )

    else:

        file.write(
            "No counterfactual found in the tested range.\n"
        )


print(
    "\nCounterfactual report saved to:"
)

print(
    "outputs/reports/counterfactual.txt"
)