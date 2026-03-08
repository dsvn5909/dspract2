# Feature Dummification

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
# Sample dataset with categorical variables
data = {
 'Color': ['Red', 'Blue', 'Green', 'Red', 'Blue'],
 'Size': ['Small', 'Large', 'Medium', 'Medium', 'Small'],
 'Label': [1, 0, 1, 0, 1]
}
df = pd.DataFrame(data)
# Perform one-hot encoding (feature dummification)
df_encoded = pd.get_dummies(df, columns=['Color', 'Size'], drop_first=True)
# Display the original and encoded dataframes
print("Original DataFrame:")
print(df)
print("\nDataFrame after Feature Dummification:")
print(df_encoded)
# Split the dataset into features (X) and target variable (y)
X = df_encoded.drop('Label', axis=1)
y = df_encoded['Label']
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
 X, y, test_size=0.2, random_state=42
)
# Train a simple model for demonstration (e.g., RandomForestClassifier)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
# Make predictions on the test set
y_pred = model.predict(X_test)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
