import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Define variable lists based on Airbnb dataset features
num_vars = ['accommodates', 'bedrooms', 'beds', 'minimum_nights', 'number_of_reviews']
cat_vars = ['neighbourhood_cleansed', 'room_type', 'property_type']

# 1. Pipeline for Numerical Features: Impute missing values with median, then scale
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# 2. Pipeline for Categorical Features: Impute missing values, then One-Hot Encode
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 3. Combine pipelines using ColumnTransformer
data_pipeline = ColumnTransformer([
    ('numerical', num_pipeline, num_vars),
    ('categorical', cat_pipeline, cat_vars)
])

# Pseudo-code execution with raw DataFrame
# airbnb_data = pd.read_csv('listings.csv.gz')
# airbnb_processed = data_pipeline.fit_transform(airbnb_data)