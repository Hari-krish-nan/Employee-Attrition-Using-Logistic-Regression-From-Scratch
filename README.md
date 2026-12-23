# Logistic Regression from Scratch (Employee Attrition)

An implementation of binary logistic regression built in Python without high-level ML estimator wrappers, using explicit matrix operations and gradient descent to analyze employee attrition probabilities and HR risk factors.

## Overview
- Sigmoid activation, binary cross-entropy loss, and vectorized gradient updates implemented directly
- Feature scaling / preprocessing workflow before training
- Evaluation of classification probabilities and risk factors on employee attrition data

## Setup & Usage
1. Clone the repository and install standard scientific Python dependencies (`numpy`, `pandas`, `matplotlib`, `scikit-learn` only for metrics/splits if used).
2. Place the attrition dataset locally if excluded by `.gitignore`.
3. Run the notebook or script to inspect loss convergence, decision boundaries, and attrition risk outputs.