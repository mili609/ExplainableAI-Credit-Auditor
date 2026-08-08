import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


# --------------------------------------------------
# 1. Load the cleaned dataset
# --------------------------------------------------

from data_loader import load_data


# --------------------------------------------------
# 2. Identify categorical and numerical features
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


# --------------------------------------------------
# 3. Preprocessing function
# --------------------------------------------------

def create_preprocessor():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    return preprocessor


# --------------------------------------------------
# 4. Train/Test Split
# --------------------------------------------------

def prepare_data():

    # Load dataset
    X, y = load_data()

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create preprocessing pipeline
    preprocessor = create_preprocessor()

    # Fit ONLY on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data using the same fitted preprocessor
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_processed,
        X_test_processed,
        preprocessor
    )


# --------------------------------------------------
# 5. Test the preprocessing
# --------------------------------------------------

if __name__ == "__main__":

    (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_processed,
        X_test_processed,
        preprocessor
    ) = prepare_data()

    print("===== ORIGINAL DATA =====")
    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)

    print("\n===== TARGET =====")
    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)

    print("\n===== AFTER PREPROCESSING =====")
    print("Processed training data:", X_train_processed.shape)
    print("Processed testing data:", X_test_processed.shape)

    print("\n===== CLASS DISTRIBUTION =====")
    print("Training:")
    print(y_train.value_counts())

    print("\nTesting:")
    print(y_test.value_counts())