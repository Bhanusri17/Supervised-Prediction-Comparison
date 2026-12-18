"""Illustrative walkthrough; exact Sheet 3 inputs were not supplied."""
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([12, 14, 16, 18, 20, 22])
model = LinearRegression().fit(X, y)
print('Regression prediction for distance 7:', model.predict([[7]]).tolist())
classifier = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, [0,0,0,1,1,1])
print('Classification predictions:', classifier.predict([[2],[5]]).tolist())
