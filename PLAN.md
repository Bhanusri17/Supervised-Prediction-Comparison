# Implementation plan
Inputs: built-in Wine features and class labels; 20 fictional distance/time pairs.
Expected outputs: class labels, numeric minutes, validation scores, held-out predictions and test report.
Order: load data, split once, validate baseline models on shared folds, vary KNN k and polynomial degree, select by development scores, evaluate selected models on untouched rows, test normal and empty inputs.
Dependencies: NumPy and scikit-learn. Fixed seed: 42.
