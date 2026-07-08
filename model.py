# 1. Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 2. Read CSV file
df = pd.read_csv("product_returns.csv")

# 3. Display first 5 records
print("First 5 records:")
print(df.head())

# 4. Display dataset shape
print("\nDataset shape:", df.shape)

# 5. Display dataset summary
print("\nDataset summary:")
print(df.describe())

# 6. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 7. Select Features (X) and Target (y)
X = df[['Product_Price', 'Delivery_Days', 'Customer_Rating', 'Purchase_Count']]
y = df['Return_Status']

# 8. Split dataset into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 9. Train Decision Tree Classifier
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# 10. Calculate Accuracy Score
y_pred = model.predict(X_test)
print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
