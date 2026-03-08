import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import metrics
import matplotlib.pyplot as plt
# Load iris dataset
iris = load_iris()
# Create DataFrame
data = pd.DataFrame(iris.data, columns=iris.feature_names)
data['target'] = iris.target
# Features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train Decision Tree model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
# Prediction
y_pred = model.predict(X_test)
# Accuracy
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
# Plot decision tree
plt.figure(figsize=(12,8))
plot_tree(model, feature_names=iris.feature_names,
          class_names=iris.target_names,
          filled=True)
plt.show()
