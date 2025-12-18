# ================================
# Titanic Data Cleaning + ML Models
# ================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

# ----------------------------
# 1. Load Dataset
# ----------------------------
df = pd.read_csv("Titanic_data.csv")

print("Initial Dataset Shape:", df.shape)

# ----------------------------
# 2. Data Cleaning (FIXED)
# ----------------------------

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values (NO inplace)
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Fare'] = df['Fare'].fillna(df['Fare'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop unnecessary columns
df = df.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ----------------------------
# 3. Feature Engineering
# ----------------------------

# Encode categorical features
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

# Family size feature
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Drop original columns
df = df.drop(columns=['SibSp', 'Parch'])

print("\nData After Feature Engineering:")
print(df.head())

# ----------------------------
# 4. Train-Test Split
# ----------------------------
X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 5. Feature Scaling
# ----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# 6. Linear Regression
# ----------------------------
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred_lr)
r2 = r2_score(y_test, y_pred_lr)

print("\n--- Linear Regression ---")
print("MSE:", mse)
print("R² Score:", r2)

# ----------------------------
# 7. Decision Tree Classifier
# ----------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

accuracy = accuracy_score(y_test, y_pred_dt)

print("\n--- Decision Tree Classifier ---")
print("Accuracy:", accuracy)

print("\nModel execution completed successfully ✅")
