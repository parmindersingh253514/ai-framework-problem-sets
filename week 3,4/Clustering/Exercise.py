import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Load Iris Data
iris = load_iris()
X, y = iris.data, iris.target

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Evaluate Accuracy across various K values
k_values = range(1, 26)
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test))
    accuracies.append(acc)

# 4. Visualize K vs. Accuracy
plt.figure(figsize=(8, 4))
plt.plot(k_values, accuracies, marker='o', linestyle='--', color='b')
plt.title('KNN: K-Value vs. Accuracy on Iris Dataset')
plt.xlabel('Value of K')
plt.ylabel('Testing Accuracy')
plt.xticks(k_values)
plt.grid(True)
plt.show()