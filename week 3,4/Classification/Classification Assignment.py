import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1. Load UCI Car Evaluation Dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
columns = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']
df = pd.read_csv(url, names=columns)

# 2. Features and Target
X = df.drop(columns=['class'])
y = df['class']

# 3. Encode Ordinal Features
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train Model
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)

# 6. Evaluate Performance
y_pred = classifier.predict(X_test)
print("Car Evaluation Classification Report:\n")
print(classification_report(y_test, y_pred))