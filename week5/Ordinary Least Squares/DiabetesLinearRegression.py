import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load data into DataFrame
diabetes = load_diabetes(as_frame=True)
df = diabetes.frame

# 2. Exploratory Data Analysis (EDA)
print("Data Summary:\n", df.describe())

# Correlation Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Diabetes Dataset Correlation Matrix")
plt.tight_layout()
plt.show()

# 3. Identify Independent (X) and Dependent (y) variables
X = df.drop(columns=['target'])
y = df['target']

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Fit Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluate Model
y_pred = model.predict(X_test)
print(f"Linear Regression R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Squared Error (MSE): {mean_squared_error(y_test, y_pred):.4f}")

# 7. Scatter plot of Actual vs Predicted values with regression trendline
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color='blue', label='Predictions')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Fit Line')
plt.xlabel("Actual Target Values")
plt.ylabel("Predicted Target Values")
plt.title("Actual vs. Predicted Diabetes Progression")
plt.legend()
plt.grid(True)
plt.show()