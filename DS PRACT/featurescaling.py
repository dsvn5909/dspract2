import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import matplotlib.pyplot as plt
#Custom Dataset ho to remove iris and replace iris - load_iris with data - pd.read_csv,
#extract numerical features ki zarurat nahi he, directly go to seperate feature and target,
#eg. X-data[['Age','Salary']], Y-data['Purchased'].map({'No':0,'Yes':1}),
#firr labels ko bas csv ke header according change kardo and done
# Load the Iris dataset
iris = load_iris()
data = pd.DataFrame(
 data=np.c_[iris['data'], iris['target']],
 columns=iris['feature_names'] + ['target']
)
# Extract numerical features
numerical_features = iris['feature_names']
# Separate features and target variable
X = data[numerical_features]
y = data['target']
# Standardization
scaler_standard = StandardScaler()
X_standardized = scaler_standard.fit_transform(X)
# Normalization (Min-Max scaling)
scaler_minmax = MinMaxScaler()
X_normalized = scaler_minmax.fit_transform(X)
# Visualize the original, standardized, and normalized features
plt.figure(figsize=(12, 4))
plt.subplot(131)
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, cmap='viridis')
plt.title('Original Features')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.subplot(132)
plt.scatter(X_standardized[:, 0], X_standardized[:, 1], c=y, cmap='viridis')
plt.title('Standardized Features')
plt.xlabel('Feature 1 (Standardized)')
plt.ylabel('Feature 2 (Standardized)')
plt.subplot(133)
plt.scatter(X_normalized[:, 0], X_normalized[:, 1], c=y, cmap='viridis')
plt.title('Normalized Features')
plt.xlabel('Feature 1 (Normalized)')
plt.ylabel('Feature 2 (Normalized)')
plt.tight_layout()
plt.show()
