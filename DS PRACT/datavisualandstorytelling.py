import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
# Step 1: Create a sample dataset
np.random.seed(42)
n_customers = 200
df = pd.DataFrame({
 'gender': np.random.choice(['Male', 'Female'], n_customers),
 'age': np.random.randint(18, 70, n_customers),
 'service_type': np.random.choice(['Internet', 'Phone', 'TV', 'Bundle'], n_customers),
 'tenure': np.random.randint(1, 60, n_customers),
 'churn': np.random.choice([0, 1], n_customers), # 0 = retained, 1 = churned
 'feature1': np.random.rand(n_customers),
 'feature2': np.random.rand(n_customers),
 'cluster': np.random.choice([0, 1, 2], n_customers)
})
# Churn rate by gender (Seaborn)
sns.countplot(data=df, x='gender', hue='churn')
plt.title('Churn Rate by Gender')
plt.show()
# Churn rate by age group (Plotly)
fig = px.histogram(df, x='age', color='churn', nbins=20, histnorm='percent')
fig.update_layout(title='Churn Rate by Age Group',
 xaxis_title='Age',
 yaxis_title='% of Customers')
fig.show()
# Churn rate by service type (Matplotlib)
service_churn = df.groupby('service_type')['churn'].mean()
plt.figure(figsize=(6,6))
plt.pie(service_churn, labels=service_churn.index, autopct="%1.1f%%")
plt.title('Churn Rate by Service Type')
plt.show()
# Correlation matrix (numeric columns only)
numeric_df = df.select_dtypes(include=np.number)
correlation_matrix = numeric_df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()
# Customer tenure vs. churn (Plotly)
fig = px.scatter(df, x='tenure', y='churn', color='churn')
fig.update_layout(title='Customer Tenure vs. Churn',
 xaxis_title='Tenure',
 yaxis_title='Churn (1=Yes, 0=No)')
fig.show()
# Customer segmentation (Plotly)
fig = px.scatter(df, x='feature1', y='feature2', color='cluster')
fig.update_layout(title='Customer Segmentation')
fig.show()
