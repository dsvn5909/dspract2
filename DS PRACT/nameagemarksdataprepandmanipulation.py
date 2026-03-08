import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.datasets import load_diabetes

# Read CSV
ds = pd.read_csv('nameagemarks.csv') #file change karo csv ke hisab se
print("Data Head: \n", ds.head())
print("\nData Describe:\n", ds.describe())

# Split input and output
X = ds.iloc[:, :-1].values
Y = ds.iloc[:, -1].values
print('\nInput : ', X)
print('\nOutput : ', Y)

# Handling missing values
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X[:, 2:4] = imputer.fit_transform(X[:, 2:4]) #range change karo csv ke hisab se agar error aaye to
print("\nNew Input with Mean value for NaN: ", X)

# Outlier detection (example with BMI)
sns.boxplot(ds['Marks']) #yaha marks ko change karo csv ke hisab se
plt.show()
print(np.where(ds['Marks'] > 0.12))
