# 1. Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# Load dataset (Replace 'train.csv' with your local file path)
df = pd.read_csv('train.csv')

# 6. Exploratory Data Analysis (EDA)
print("Dataset Shape:", df.shape)
print("\nTarget Summary:\n", df['SalePrice'].describe())

# Plot distribution of target variable
plt.figure(figsize=(8, 4))
sns.histplot(df['SalePrice'], kde=True)
plt.title('Distribution of SalePrice')
plt.show()

# 2. Identify Dependent (y) and Independent (X) variables
X = df.drop(columns=['SalePrice', 'Id'])  # Drop target and identifier column
y = df['SalePrice']

# Identify numerical and categorical columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# 3, 4, 5. Pipelines for Handling Missing Values, Categorical Values, and Feature Scaling
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_cols),
    ('cat', cat_transformer, cat_cols)
])

# 7. Split dataset into Training and Test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Combine Preprocessor with Model Pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model performance
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"\nTraining R^2 Score: {train_score:.4f}")
print(f"Testing R^2 Score: {test_score:.4f}")