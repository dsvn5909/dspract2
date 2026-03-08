import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.datasets import load_diabetes

# Read CSV
ds = pd.read_csv('agesalary.csv')
print("Data Head: \n", ds.head())
print("\nData Describe:\n", ds.describe())

# Split input and output
X = ds.iloc[:, :-1].values
Y = ds.iloc[:, -1].values
print('\nInput : ', X)
print('\nOutput : ', Y)

# Handling missing values
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X[:, 1:3] = imputer.fit_transform(X[:, 1:3])
print("\nNew Input with Mean value for NaN: ", X)

# Load diabetes dataset
db = load_diabetes()
df_db = pd.DataFrame(db.data, columns=db.feature_names)
print(df_db.head())

# Outlier detection (example with BMI)
sns.boxplot(df_db['bmi'])
plt.show()
print(np.where(df_db['bmi'] > 0.12))

# Sorting
sorted_df = df_db.sort_values(by=['age'])
print(sorted_df)

# Filtering rows
a = df_db.query('age > 0')
print(a)

# Filtering columns
b = df_db.filter(['age', 'bp'])
print(b)

# Grouping data
g = df_db.groupby('age')
print(g.first())
