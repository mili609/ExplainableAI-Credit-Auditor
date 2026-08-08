import subprocess
import sys


scripts = [
    "src/data_loader.py",
    "src/preprocessing.py",
    "src/model.py",
    "src/explain_regulator.py",
    "src/fairness.py",
    "src/explain_loan_officer.py",
    "src/explain_customer.py",
    "src/counterfactual.py",
]


print("=" * 60)
print("EXPLAINABLE AI CREDIT AUDITOR")
print("=" * 60)


for script in scripts:

    print("\n" + "=" * 60)
    print(f"RUNNING: {script}")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, script]
    )

    if result.returncode != 0:

        print(f"\nERROR: {script} failed.")

        sys.exit(result.returncode)


print("\n" + "=" * 60)
print("ALL ANALYSES COMPLETED SUCCESSFULLY")
print("=" * 60)