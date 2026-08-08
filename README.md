# Explainable AI for FinTech Credit Risk Auditor

## 1. Project Title

Explainable AI for FinTech Credit Risk Auditor

## 2. Project Overview

This project implements an explainability workflow for a credit-risk classification task within a FinTech context. The repository uses the South German Credit dataset from the UCI Machine Learning Repository and trains a black-box Random Forest model to predict whether an applicant represents good or bad credit risk.

The work is organised around three stakeholder perspectives:

1. Regulator
2. Loan Officer / Loan Approver
3. Customer

In addition to prediction and evaluation, the project includes global SHAP-based explanations, a fairness audit, individual SHAP explanations for a selected application, and a model-based counterfactual explanation for a rejected case.

## 3. Problem Statement

Credit-risk modelling often relies on complex machine-learning systems that are difficult to interpret. In a financial setting, a prediction alone is not sufficient. It is also important to understand:

- why a model produced a given decision,
- which features influence the model globally,
- whether outcomes differ across groups,
- how an individual application was assessed,
- and how a rejected application might be changed in a model-based sense.

This project addresses those questions using explainable AI methods while keeping the scope limited to model interpretation rather than claiming real-world causality or guaranteed approval.

## 4. Objectives

The project objectives are to:

- build a data pipeline and train a black-box credit-risk model,
- evaluate the model using standard classification metrics,
- explain model behaviour globally using SHAP,
- explain a selected application from a loan-officer perspective,
- provide a customer-facing explanation in plain language,
- perform a fairness audit for an available grouping variable,
- generate a counterfactual explanation for a rejected case,
- and document the results and limitations clearly.

## 5. Assignment Requirements / Rubric Mapping

The repository is structured to align with the assignment rubric as follows.

| Rubric Component | Weight | How the project addresses it |
| --- | ---: | --- |
| Data Pipeline & Black-Box Model | 15% | The project loads the dataset, performs preprocessing, trains a Random Forest classifier, and evaluates its performance. |
| Regulator | 25% | The project provides global SHAP feature importance, summary plots, and a fairness audit. |
| Loan Officer | 20% | The project generates individual SHAP-based explanations for a selected application. |
| Customer | 25% | The project produces a plain-language explanation and a model-based counterfactual explanation for a rejected case. |
| Documentation | 15% | This README documents the pipeline, model, outputs, limitations, and usage instructions. |

## 6. Dataset

The project uses the South German Credit dataset from the UCI Machine Learning Repository.

The dataset is loaded through the code in src/data_loader.py and contains:

- 1,000 records,
- 20 predictor variables,
- 1 target variable named credit_risk,
- 700 good-credit-risk observations,
- 300 bad-credit-risk observations,
- and no missing values in the loaded dataset.

## 7. Dataset Features / Target

The target variable is credit_risk.

- 1 = Good Credit Risk
- 0 = Bad Credit Risk

The predictor variables are renamed into the following English-language feature names in the data loading step:

- status
- duration
- credit_history
- purpose
- amount
- savings
- employment_duration
- installment_rate
- personal_status_sex
- other_debtors
- present_residence
- property
- age
- other_installment_plans
- housing
- number_credits
- job
- people_liable
- telephone
- foreign_worker

## 8. Technologies Used

The implementation uses the following Python libraries and tools:

- Python
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- shap
- ucimlrepo

## 9. Project Architecture / Pipeline

The project follows this workflow.

```mermaid
flowchart TD
    A[Dataset] --> B[Data Loading]
    B --> C[Cleaning / Renaming]
    C --> D[Feature and Target Split]
    D --> E[Preprocessing]
    E --> F[Random Forest Model]
    F --> G[Predictions]
    G --> H[Model Evaluation]
    H --> I[Global Explainability]
    H --> J[Fairness Audit]
    H --> K[Individual Explanations]
    H --> L[Counterfactuals]
```

A second diagram highlights the three stakeholder perspectives.

```mermaid
flowchart LR
    A[Regulator] --> B[Global SHAP + Fairness]
    C[Loan Officer] --> D[Individual Explanation]
    E[Customer] --> F[Plain Language + Counterfactual]
```

## 10. Project Folder Structure

```text
ExplainableAI_Credit_Auditor/
├── data/
├── notebooks/
├── outputs/
│   ├── figures/
│   └── reports/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── explain_regulator.py
│   ├── fairness.py
│   ├── explain_loan_officer.py
│   ├── explain_customer.py
│   ├── counterfactual.py
│   └── run_all.py
├── README.md
└── requirements.txt
```

## 11. Data Preprocessing

The preprocessing workflow is implemented in src/preprocessing.py.

The steps are:

1. Load the dataset using src/data_loader.py.
2. Identify categorical and numerical features.
3. Apply a scikit-learn ColumnTransformer.
4. Use OneHotEncoder for categorical variables with handle_unknown="ignore".
5. Pass numerical features through without scaling.
6. Split the data into training and testing sets using train_test_split with test_size=0.20, random_state=42, and stratify=y.
7. Fit the preprocessing pipeline on the training data only and transform the test data with the same fitted transformer.

This approach ensures that the preprocessing step is fitted only on training data and is consistent with the evaluation setup.

## 12. Black-Box Model

The predictive model is implemented in src/model.py.

The classifier is a Random Forest model configured as follows:

- n_estimators = 300
- random_state = 42
- class_weight = "balanced"
- n_jobs = -1

The model is trained on the preprocessed training data and evaluated on the preprocessed test data.

## 13. Model Evaluation

The model evaluation results from the current project run are:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.7600 |
| Precision | 0.8333 |
| Recall | 0.8214 |
| F1 Score | 0.8273 |
| ROC-AUC | 0.8255 |

The confusion matrix produced by the project is:

| Actual \ Predicted | Predicted Bad | Predicted Good |
| --- | ---: | ---: |
| Actual Bad | 37 | 23 |
| Actual Good | 25 | 115 |

## 14. Regulator Perspective

The regulator-oriented analysis is implemented in src/explain_regulator.py and src/fairness.py.

### Global SHAP

Global SHAP values are computed for the test set using a TreeExplainer. The analysis produces:

- outputs/figures/shap_global_importance.png
- outputs/figures/shap_summary_plot.png

The top global encoded features observed in the current run are:

- status_4 = 0.067686
- status_1 = 0.051266
- duration = 0.037783
- savings_1 = 0.029783
- credit_history_4 = 0.029129
- amount = 0.026229
- age = 0.016097

### Feature Importance

The SHAP-based feature-importance plot summarises the average magnitude of feature contributions across the test set. These values are model-based attribution scores and should be interpreted as part of the explanation workflow rather than as proof of causal effect.

### Fairness Audit

The fairness analysis uses the grouping variable foreign_worker.

Observed groups in the test set are:

- Group 1: 5 observations
- Group 2: 195 observations

The current audit results are:

| Metric | Value |
| --- | ---: |
| Group 1 approval rate | 60.00% |
| Group 2 approval rate | 69.23% |
| Demographic Parity Difference | 0.0923 |
| Equal Opportunity Difference | -0.1825 |
| Disparate Impact Ratio | 1.1538 |

The report is saved to outputs/reports/fairness_results.csv.

### Fairness Limitations

These fairness results should be interpreted cautiously because the audit group is highly imbalanced. The smaller group contains only 5 test observations, so the results are unstable and should not by themselves establish fairness, unfairness, or legal compliance. The analysis is intended as an illustrative auditing step rather than a legal or regulatory conclusion.

## 15. Loan Officer Perspective

The loan-officer explanation is implemented in src/explain_loan_officer.py.

For the selected application in the current run:

- Prediction = REJECTED / BAD CREDIT RISK
- Good-risk probability = 46.67%

The most influential local SHAP factors reported for this example are:

- status_1 = -0.0768
- duration = +0.0577
- installment_rate = +0.0554
- status_4 = -0.0460
- amount = +0.0396
- age = -0.0227

The explanation table is stored in outputs/reports/loan_officer_shap.csv.

## 16. Customer Perspective

The customer-facing explanation is implemented in src/explain_customer.py.

For the selected example, the generated plain-language explanation states:

- Prediction = NOT APPROVED
- Good-risk probability = 46.67%

The report is saved to outputs/reports/customer_explanation.txt.

This explanation is written in simple language and is intended to help the customer understand which factors contributed to the model's output. It is not a guarantee of real-world approval or denial.

## 17. Counterfactual Explanation

The counterfactual analysis is implemented in src/counterfactual.py.

For the selected rejected application, the current run found a single-feature counterfactual by changing duration from 15 to 8. The resulting model-based outcome was:

- Original prediction = REJECTED
- New prediction = APPROVED
- Original good-risk probability = 46.67%
- New good-risk probability = 51.67%

This counterfactual is model-based only. It does not guarantee real-world loan approval and should be treated as an illustrative explanation of how a small change in one input could alter the model's output under the trained classifier.

The report is saved to outputs/reports/counterfactual.txt.

## 18. Ethical Considerations

The project is intended as an educational and analytical exercise in explainable AI for credit-risk assessment. It does not claim legal compliance, regulatory approval, or production readiness.

The results should be interpreted carefully because:

- SHAP values are feature-attribution scores rather than causal evidence,
- fairness metrics are limited by sample size and the chosen grouping variable,
- and model-based explanations should not be treated as guarantees of future outcomes.

## 19. Limitations

The current implementation has several limitations:

- The fairness audit is based on one grouping variable and a highly imbalanced test split.
- The counterfactual search is limited to a set of numeric features and a fixed set of percentage changes.
- The project does not include external validation, policy simulation, or regulatory decision-making workflows.
- The explanations are model-based and should not be interpreted as real-world causal statements.

## 20. Installation

Create and activate a virtual environment if desired, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, the equivalent commands are:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 21. How to Run

The full analysis can be run with:

```bash
python src/run_all.py
```

The individual scripts may also be run directly:

```bash
python src/data_loader.py
python src/preprocessing.py
python src/model.py
python src/explain_regulator.py
python src/fairness.py
python src/explain_loan_officer.py
python src/explain_customer.py
python src/counterfactual.py
```

## 22. Generated Outputs

The current project run generates the following outputs:

- Figures:
  - outputs/figures/shap_global_importance.png
  - outputs/figures/shap_summary_plot.png
- Reports:
  - outputs/reports/fairness_results.csv
  - outputs/reports/loan_officer_shap.csv
  - outputs/reports/customer_explanation.txt
  - outputs/reports/counterfactual.txt

## 23. Results Summary

The current implementation produced the following key results:

- Dataset: 1,000 records, 20 predictors, 1 target variable.
- Model: Random Forest with 300 estimators, random_state=42, and class_weight="balanced".
- Test performance: accuracy 0.7600, precision 0.8333, recall 0.8214, F1 score 0.8273, ROC-AUC 0.8255.
- Global SHAP analysis identified status-related features and duration as important contributors.
- Fairness analysis showed a difference between the examined groups, but the results should be interpreted cautiously due to the small sample size in one group.
- The selected application was predicted as rejected with a good-risk probability of 46.67%.
- A model-based counterfactual changed the prediction from rejected to approved by modifying duration from 15 to 8.

## 24. Conclusion

This repository provides a structured explainable AI workflow for a credit-risk classification task. It demonstrates how a black-box model can be evaluated and explained from multiple perspectives: regulator, loan officer, and customer. The project also illustrates the importance of caution when interpreting model explanations, especially in sensitive financial contexts.

## 25. Viva / Key Questions

Possible viva questions and discussion points include:

- Why is explainability important in credit-risk applications?
- How does SHAP help interpret a black-box model?
- What is the difference between a model-based explanation and a causal explanation?
- Why should fairness results be interpreted carefully in small or imbalanced groups?
- What is the difference between an explanation for a regulator and an explanation for a customer?
