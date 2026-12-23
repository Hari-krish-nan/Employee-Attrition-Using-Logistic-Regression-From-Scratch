# Logistic Regression from Scratch (Employee Attrition)

Binary logistic regression implemented in NumPy using explicit matrix operations and gradient descent on the IBM HR Employee Attrition dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`), using `Age`, `MonthlyIncome`, `TotalWorkingYears`, `YearsAtCompany`, and `OverTime`[cite: 4].

## Highlights
- Train/validation/test split (`75% / 12.5% / 12.5%`, `seed=42`) with `StandardScaler` fit on the training split only[cite: 4]
- Manual sigmoid and vectorized gradient-descent training loop (`lr=0.05`, `5000` iterations)[cite: 4]
- Threshold tuning (`0.20` chosen on validation) to handle ~16% attrition imbalance, plus ROC/PR curves and FP/FN error analysis[cite: 4]
- Test results at threshold `0.20`: `0.7500` accuracy, `0.2128` precision, `0.5263` recall, `0.3030` F1, `0.6986` ROC-AUC, `0.2508` PR-AUC[cite: 4]

## Setup & Notes
- Place `WA_Fn-UseC_-HR-Employee-Attrition.csv` locally (excluded via `.gitignore`).
- Run the notebook cells in order to reproduce coefficients, threshold tuning, and plots[cite: 4].
