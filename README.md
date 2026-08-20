# Credit Risk Prediction

A machine learning project that predicts whether a customer is **low-risk or high-risk/defaulted** based on financial and behavioural data.

This project was built to gain hands-on experience with applying machine learning to a FinTech use case, covering the full workflow from data preprocessing to model evaluation.

## Project Objective

The goal of this project is to use customer financial and behavioural information to predict credit risk.

The target variable is binary:

- `0` = Low-risk / non-defaulted
- `1` = High-risk / defaulted

## Dataset

The dataset contains 2,019 records and initially includes 8 input features.

### Original Features

| Feature                 | Description                               |
| ----------------------- | ----------------------------------------- |
| `monthly_income`        | Customer's monthly income                 |
| `monthly_expense`       | Customer's monthly expenses               |
| `age`                   | Customer's age                            |
| `has_smartphone`        | Whether the customer has a smartphone     |
| `has_wallet`            | Whether the customer has a digital wallet |
| `avg_wallet_balance`    | Average wallet balance                    |
| `on_time_payment_ratio` | Proportion of payments made on time       |
| `num_loans_taken`       | Number of loans taken                     |

### Target

| Value | Meaning                  |
| ----- | ------------------------ |
| `0`   | Low-risk / non-defaulted |
| `1`   | High-risk / defaulted    |

## Feature Engineering

In addition to the original features, I created several financial indicators to provide the models with more meaningful information.

### Expense-to-Income Ratio

```python
monthly_expense / monthly_income
```

Measures how much of a customer's income is being used for expenses.

### Disposable Income

```python
monthly_income - monthly_expense
```

Represents the amount of income remaining after expenses.

### Wallet-to-Income Ratio

```python
avg_wallet_balance / monthly_income
```

Provides an indication of the customer's wallet balance relative to their income.

## Machine Learning Pipeline

The project follows the following workflow:

```text
Dataset
   ↓
Data Exploration
   ↓
Feature Engineering
   ↓
Separate X and y
   ↓
80/20 Train-Test Split
   ↓
Feature Scaling
   ↓
Model Training
   ↓
Prediction
   ↓
Model Evaluation
   ↓
Model Comparison
```

### 1. Separate Features and Target

```python
X = df.drop("target", axis=1)
y = df["target"]
```

- `X` contains the information given to the model.
- `y` contains the outcome the model is trying to predict.

### 2. Train-Test Split

The dataset is divided into:

- **80% training data**
- **20% testing data**

Stratification is used to maintain a similar proportion of the two target classes in both sets.

### 3. Feature Scaling

`StandardScaler` is used to standardize the numerical features.

The scaler is fitted only on the training data and the same learned statistics are then used to transform the test data.

This helps prevent data leakage.

## Models Tested

Three classification algorithms were compared:

### Logistic Regression

Used as a baseline classification model.

### Decision Tree

Uses a series of decision rules to classify customers.

### Random Forest

An ensemble model consisting of multiple decision trees whose predictions are combined to produce the final prediction.

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### Random Forest Results

The Random Forest achieved:

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **98.02%** |
| Precision | **98.89%** |
| Recall    | **96.74%** |
| F1 Score  | **97.80%** |

### Confusion Matrix

```text
[[218   2]
 [  6 178]]
```

This means:

- 218 low-risk customers were correctly classified.
- 2 low-risk customers were incorrectly classified as high-risk.
- 6 high-risk customers were incorrectly classified as low-risk.
- 178 high-risk customers were correctly classified.

## Model Selection

Random Forest achieved the strongest overall performance among the models tested.

However, the reported performance is based on a single held-out test set. Further validation, such as cross-validation and testing on an independent external dataset, would be required before considering the model suitable for real-world deployment.

## Key Learning Points

Through this project, I gained practical experience with:

- Supervised machine learning
- Binary classification
- Train-test splitting
- Stratified sampling
- Feature scaling
- Feature engineering
- Logistic Regression
- Decision Trees
- Random Forest
- Model comparison
- Accuracy, precision, recall and F1
- Confusion matrices
- Avoiding data leakage
- Evaluating model limitations

## Limitations

This project is intended as a learning and portfolio project rather than a production credit-risk system.

Some limitations include:

- The dataset contains only 2,019 records.
- Evaluation is based on a single train-test split.
- The dataset may not fully represent real-world borrowers.
- Further cross-validation would provide a more robust estimate of model performance.
- External validation would be required before applying the model to real-world lending decisions.
- Real-world credit-risk systems would also need to consider explainability, fairness, regulatory requirements and ongoing model monitoring.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Logistic Regression
- Decision Tree
- Random Forest
- StandardScaler
- Git / GitHub

## ▶️ How to Run

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate into the project:

```bash
cd credit-risk-predictor
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python train.py
```

## Future Improvements

Potential next steps include:

- Cross-validation
- Hyperparameter tuning
- Feature importance analysis
- Testing additional models such as KNN, SVM and gradient boosting
- External dataset validation
- Model explainability
- Model deployment

````

### Before you push it

You should also make sure you have a `requirements.txt`:

```bash
pip freeze > requirements.txt
````

And a `.gitignore`:

```text
venv/
__pycache__/
*.pyc
.DS_Store
```

**Important:** Don't upload your `venv` folder to GitHub.

Your final project should look like:

```text
credit-risk-predictor/
│
├── data/
│   └── data_for_training.csv
│
├── train.py
├── download_data.py
├── requirements.txt
├── README.md
└── .gitignore
```
