import pandas as pd
import zipfile
import urllib.request
import io


# --------------------------------------------------
# 1. Download official UCI South German Credit data
# --------------------------------------------------

url = "https://archive.ics.uci.edu/static/public/522/south+german+credit.zip"

print("Downloading South German Credit dataset...")

with urllib.request.urlopen(url) as response:
    zip_data = response.read()


# --------------------------------------------------
# 2. Open ZIP and read SouthGermanCredit.asc
# --------------------------------------------------

with zipfile.ZipFile(io.BytesIO(zip_data)) as z:

    print("Files in ZIP:")
    print(z.namelist())

    with z.open("SouthGermanCredit.asc") as file:
        df = pd.read_csv(
            file,
            sep=r"\s+",
            header=0
        )


# --------------------------------------------------
# 3. Rename columns into understandable English names
# --------------------------------------------------

column_names = [
    "status",
    "duration",
    "credit_history",
    "purpose",
    "amount",
    "savings",
    "employment_duration",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "present_residence",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "number_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker",
    "credit_risk"
]

df.columns = column_names


# --------------------------------------------------
# 4. Convert all columns to numeric
# --------------------------------------------------

df = df.apply(pd.to_numeric)


# --------------------------------------------------
# 5. Separate features and target
# --------------------------------------------------

X = df.drop("credit_risk", axis=1)

y = df["credit_risk"]


# --------------------------------------------------
# 6. Display dataset information
# --------------------------------------------------

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== TARGET DISTRIBUTION =====")
print(y.value_counts())

print("\n===== FEATURE SHAPE =====")
print(X.shape)

print("\n===== TARGET SHAPE =====")
print(y.shape)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    
def load_data():
     return X, y