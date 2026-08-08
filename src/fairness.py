import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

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
# 2. Make predictions
# --------------------------------------------------

y_pred = model.predict(X_test_processed)


# --------------------------------------------------
# 3. Select an available audit group
# --------------------------------------------------

group_column = "foreign_worker"

group_values = sorted(
    X_test[group_column].unique()
)

print("\n===== FAIRNESS AUDIT =====")

print(
    f"Audit group: {group_column}"
)

print(
    f"Groups found: {group_values}"
)


# --------------------------------------------------
# 4. Calculate group-level statistics
# --------------------------------------------------

results = []

for group in group_values:

    mask = X_test[group_column] == group

    actual = y_test[mask]

    predicted = y_pred[mask]

    # Approval / positive prediction rate
    approval_rate = predicted.mean()

    # True Positive Rate
    actual_positive = actual == 1

    if actual_positive.sum() > 0:

        true_positive_rate = (
            predicted[actual_positive].mean()
        )

    else:

        true_positive_rate = np.nan

    results.append(
        {
            "group": group,
            "sample_count": mask.sum(),
            "approval_rate": approval_rate,
            "true_positive_rate": true_positive_rate
        }
    )


fairness_df = pd.DataFrame(results)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("\n===== GROUP RESULTS =====")

print(
    fairness_df.to_string(index=False)
)


# --------------------------------------------------
# 6. Calculate fairness metrics
# --------------------------------------------------

if len(fairness_df) == 2:

    group_0 = fairness_df.iloc[0]
    group_1 = fairness_df.iloc[1]

    # Demographic Parity Difference
    demographic_parity_difference = (
        group_1["approval_rate"]
        -
        group_0["approval_rate"]
    )

    # Equal Opportunity Difference
    equal_opportunity_difference = (
        group_1["true_positive_rate"]
        -
        group_0["true_positive_rate"]
    )

    # Disparate Impact Ratio
    if group_0["approval_rate"] != 0:

        disparate_impact_ratio = (
            group_1["approval_rate"]
            /
            group_0["approval_rate"]
        )

    else:

        disparate_impact_ratio = np.nan


    print("\n===== FAIRNESS METRICS =====")

    print(
        f"Demographic Parity Difference: "
        f"{demographic_parity_difference:.4f}"
    )

    print(
        f"Equal Opportunity Difference: "
        f"{equal_opportunity_difference:.4f}"
    )

    print(
        f"Disparate Impact Ratio: "
        f"{disparate_impact_ratio:.4f}"
    )


# --------------------------------------------------
# 7. Save report
# --------------------------------------------------

os.makedirs(
    "outputs/reports",
    exist_ok=True
)

fairness_df.to_csv(
    "outputs/reports/fairness_results.csv",
    index=False
)


print("\n===== FAIRNESS ANALYSIS COMPLETE =====")

print(
    "Report saved to:"
)

print(
    "outputs/reports/fairness_results.csv"
)