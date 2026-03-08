import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import matplotlib.pyplot as plt
# Load dataset
data = pd.read_csv("purchasedfeaturescaling.csv")
# Select numerical features
X = data[['Age', 'Salary']]
# Target variable
y = data['Purchased'].map({'No':0, 'Yes':1})
# Standardization
scaler_standard = StandardScaler()
X_standardized = scaler_standard.fit_transform(X)
# Normalization
scaler_minmax = MinMaxScaler()
X_normalized = scaler_minmax.fit_transform(X)
# Plot
plt.figure(figsize=(12,4))
# Original
plt.subplot(131)
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=y)
plt.title("Original Features")
plt.xlabel("Age")
plt.ylabel("Salary")
# Standardized
plt.subplot(132)
plt.scatter(X_standardized[:,0], X_standardized[:,1], c=y)
plt.title("Standardized Features")
# Normalized
plt.subplot(133)
plt.scatter(X_normalized[:,0], X_normalized[:,1], c=y)
plt.title("Normalized Features")
plt.tight_layout()
plt.show()
