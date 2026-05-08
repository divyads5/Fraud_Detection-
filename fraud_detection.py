# STEP 1: Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE
import joblib


# STEP 2: Load Dataset
print("Step 1: Loading dataset...")
df = pd.read_csv("data/creditcard.csv")

print("Dataset shape:", df.shape)


# STEP 3: Check Class Distribution
print("\nStep 2: Class distribution:")
print(df['Class'].value_counts())


# STEP 4: Preprocessing
print("\nStep 3: Preprocessing...")

# Scale Amount column
scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])

# Drop Time column
df = df.drop(['Time'], axis=1)


# STEP 5: Split Data
print("\nStep 4: Splitting data...")

X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# STEP 6: Handle Imbalance using SMOTE
print("\nStep 5: Applying SMOTE...")

sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("Balanced data:", np.bincount(y_train_res))


# STEP 7: Train Model
print("\nStep 6: Training Random Forest model...")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_res, y_train_res)


# STEP 8: Evaluate Model
print("\nStep 7: Evaluating model...")

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("ROC-AUC Score:", roc_auc_score(y_test, y_pred))


# STEP 9: Save Model
print("\nStep 8: Saving model...")

joblib.dump(model, "model.pkl")

print("\n✅ DONE! Model saved as model.pkl")


# STEP 10: Test Prediction
print("\nStep 9: Testing sample prediction...")

sample = X_test.iloc[0].values.reshape(1, -1)
result = model.predict(sample)

if result[0] == 1:
    print("⚠️ Fraud Transaction")
else:
    print("✅ Normal Transaction")