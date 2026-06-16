# Credit Risk Prediction System

## Overview

This project is about a system that uses machine learning to predict if a customer has a credit risk or a low credit risk. It looks at the customers banking information to make this prediction.

The system tries out different machine learning algorithms and picks the one that works best for making predictions.

---

## Features

* The system gets the data ready. Cleans it up

* It changes the categories into numbers that the computer can understand

* It scales the features so they are all on the level

* It compares the models and sees which one is the best

* It picks the model automatically

* It makes a report that shows how well the model is working

* It can predict the credit risk in time

* It tells us if the customer has a credit risk or a low credit risk

---

## Machine Learning Models Used

1. Logistic Regression

2. Support Vector Machine

3. Decision Tree Classifier

4. Random Forest Classifier

The model that is the most accurate is the one that gets picked for making the predictions.

---

## Dataset

The dataset is in a file called

```text

credit_risk_dataset.csv

```

### Features Used

| Feature                    |

| -------------------------- |

| age                        |

gender                     |

| employment_status          |

| annual_income              |

| account_age_months         |

| avg_monthly_balance        |

| num_deposits_per_month     |

| avg_deposit_amount         |

debit_card_usage_frequency |

| debit_card_spending        |

| mobile_banking_logins      |

| online_transfer_frequency  |

| atm_withdrawal_frequency   |

| credit_score               |

| num_open_loans             |

| total_outstanding_debt     |

| late_payment_count         |

Loan_default_history       |

| fraud_flag                 |

| loan_application_amount    |

### Target Variable

```text

credit_risk

```

* 0 means the customer has a low credit risk

* 1 means the customer has a high credit risk

---

## Technologies Used

* Python is the programming language used

* Pandas is used to work with the data

* NumPy is used for operations

* Scikit-Learn is used for machine learning

---

## Required Libraries

To install the required libraries use the following command:

```bash

pip install pandas numpy scikit-learn

```

---

## Project Structure

The project has the following structure:

```text

Credit-Risk-Prediction/

│

├── credit_risk_dataset.csv

├── credit_risk_prediction.py

├── README.md

└── requirements.txt

```

---

## How It Works

### Step 1: Load Dataset

The dataset is loaded using Pandas.

```Python

df = pd.read_csv("credit_risk_dataset.csv")

```

### Step 2: Data Preprocessing

The system removes any columns and cleans up the categorical data. It also changes the categories into numbers that the computer can understand.

### Step 3: Train-Test Split

The dataset is split into two parts:

* 80% is used for training the model

* 20% is used for testing the model

### Step 4: Feature Scaling

The system scales the features so they are all on the level. This is done for the Logistic Regression and Support Vector Machine models.

### Step 5: Model Training

The system trains different models, including Logistic Regression, Support Vector Machine, Decision Tree and Random Forest.

### Step 6: Model Evaluation

The system looks at how each model is working by using metrics such as accuracy score, classification report and confusion matrix.

### Step 7: Best Model Selection

The system picks the model that's the most accurate.

### Step 8: User Prediction

The user enters their banking and financial details, such as age, gender, employment status and annual income.

The system then predicts if the user has a credit risk or a low credit risk.

---

## Sample Output

The system shows the results of the model comparison, including the accuracy of each model.

```Text

========== MODEL COMPARISON ==========

Logistic Regression: 91.50%

SVM: 93.20%

Decision Tree: 89.80%

Random Forest: 95.10%

Best Model: Random Forest

Best Accuracy: 95.10%

```

It also shows the prediction result, including the model used and its accuracy.

```Text

========== RESULT ==========

LOW CREDIT RISK

Model Used: Random Forest

Accuracy: 95.10%

```

---

## Future Improvements

There are ways to improve the system, such as:

* Adding models, like XGBoost Classifier

* Tuning the hyperparameters to get results

* Creating a graphical user interface using Tkinter

* Building a web application using Flask or Django

* Deploying the model, on the cloud

* Creating a real-time banking dashboard

---

## Learning Outcomes

This project teaches us about:

* Getting the data ready and cleaning it up

* Changing categories into numbers that the computer can understand

* Using classification algorithms

* Evaluating the models to see which one is the best

* Analyzing credit risk

* Building world financial prediction systems

---

## Author

**Harsh Jadon**

This is a machine learning project that predicts credit risk.
