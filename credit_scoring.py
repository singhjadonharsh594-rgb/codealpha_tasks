import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# LOAD DATASET

df = pd.read_csv("credit_risk_dataset.csv")

print("\nDataset Preview:")
print(df.head())

# DROP CUSTOMER ID

if "customer_id" in df.columns:
    df.drop("customer_id", axis=1, inplace=True)

# CLEAN CATEGORICAL DATA
df["gender"] = df["gender"].astype(str).str.strip().str.lower()

df["employment_status"] = (
    df["employment_status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# ENCODE CATEGORICAL COLUMNS
le_gender = LabelEncoder()
le_emp = LabelEncoder()

df["gender"] = le_gender.fit_transform(df["gender"])

df["employment_status"] = le_emp.fit_transform(
    df["employment_status"]
)

print("\nAvailable Gender Values:")
print(list(le_gender.classes_))

print("\nAvailable Employment Status Values:")
print(list(le_emp.classes_))

# FEATURES & TARGET

X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

print("\nTotal Features:", X.shape[1])

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# FEATURE SCALING

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# MODELS
models = {

    "Logistic Regression":
        LogisticRegression(max_iter=10000),

    "SVM":
        SVC(),

    "Decision Tree":
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=10,
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
}

# MODEL TRAINING & COMPARISON
best_model = None
best_model_name = ""
best_accuracy = 0

results = []

print("\n========== MODEL COMPARISON ==========\n")

for name, model in models.items():

    if name in ["Logistic Regression", "SVM"]:
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)

    else:

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    results.append([name, acc])

    print(f"{name}: {acc * 100:.2f}%")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name

# BEST MODEL

print("\n=================================")
print("Best Model:", best_model_name)
print(f"Best Accuracy: {best_accuracy*100:.2f}%")

# MODEL RANKING

results_df = pd.DataFrame(results,columns=["Model", "Accuracy"])

results_df["Accuracy"] = results_df["Accuracy"] * 100

print("\nModel Ranking:\n")

print(results_df.sort_values(by="Accuracy",ascending=False))

# CLASSIFICATION REPORT

if best_model_name in ["Logistic Regression","SVM"]:
    best_pred = best_model.predict(
        X_test_scaled
    )

else:
    best_pred = best_model.predict(X_test)

print("\nClassification Report:\n")

print(classification_report(y_test,best_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test,best_pred))

# USER INPUT SECTION

print("\n========== CREDIT RISK PREDICTION ==========\n")

age = float(input("Age: "))
gender = input("Gender (female/male/other): ").strip().lower()
employment = input("Employment Status: ").strip().lower()
annual_income = float(input("Annual Income: "))
account_age_months = float(input("Account Age (Months): "))
avg_monthly_balance = float(input("Average Monthly Balance: "))
num_deposits_per_month = float(input("Number of Deposits Per Month: "))
avg_deposit_amount = float(input("Average Deposit Amount: "))
debit_card_usage_frequency = float(input("Debit Card Usage Frequency: "))
debit_card_spending = float(input("Debit Card Spending: "))
mobile_banking_logins = float(input("Mobile Banking Logins: "))
online_transfer_frequency = float(input("Online Transfer Frequency: "))
atm_withdrawal_frequency = float(input("ATM Withdrawal Frequency: "))
credit_score = float(input("Credit Score: "))
num_open_loans = float(input("Number of Open Loans: "))
total_outstanding_debt = float(input("Total Outstanding Debt: "))
late_payment_count = int(input("Late Payment Count: "))
loan_default_history = int(input("Loan Default History (0/1): "))
fraud_flag = int(input("Fraud Flag (0/1): "))
loan_application_amount = float(input("Loan Application Amount: "))

# ENCODE USER INPUT

gender_encoded = le_gender.transform([gender])[0]
employment_encoded = le_emp.transform([employment])[0]

# CREATE USER DATA

user_data = np.array([[
    age,
    gender_encoded,
    employment_encoded,
    annual_income,
    account_age_months,
    avg_monthly_balance,
    num_deposits_per_month,
    avg_deposit_amount,
    debit_card_usage_frequency,
    debit_card_spending,
    mobile_banking_logins,
    online_transfer_frequency,
    atm_withdrawal_frequency,
    credit_score,
    num_open_loans,
    total_outstanding_debt,
    late_payment_count,
    loan_default_history,
    fraud_flag,
    loan_application_amount
]])
# SCALE USER DATA IF NEEDED

if best_model_name in ["Logistic Regression","SVM"]:

    user_data = scaler.transform(user_data)

# PREDICTION

prediction = best_model.predict(user_data)

print("\n========== RESULT ==========\n")
if prediction[0] == 1:
    print("HIGH CREDIT RISK")

else:
    print("LOW CREDIT RISK")

print("\nModel Used:", best_model_name)
print(f"Accuracy: {best_accuracy*100:.2f}%")
    





