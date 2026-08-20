# taking in pandas for a working table / data
# pd is a short name for pandas
import pandas as pd

# allows model to split data set into training and test sets
from sklearn.model_selection import train_test_split

# you need to scale the data to standardise it
# raw data -> standard scaler -> standardised data -> logistic regression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
# csv file -> pd.read_csv() -> df (something like bt1101)
df = pd.read_csv("data/data_for_training.csv")


df["expense_to_income"] = (
    df["monthly_expense"] / df["monthly_income"]
)

df["disposable_income"] = (
    df["monthly_income"] - df["monthly_expense"]
)

df["wallet_to_income"] = (
    df["avg_wallet_balance"] / df["monthly_income"]
)

# x = features / input info
# .drop = everything in dataset except for "target" column
X = df.drop("target", axis=1)

# y = target column
y = df["target"]

# X train and y train -> exam data
# X test and y test -> study data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42, #under the test set, how many gets to go and test at a time -- js a random number, does or does notimporve accuract by changing idk idc
    stratify=y #this mean that looking under "target column" of the overall data set, we get the ratio of 0 and 1, and we further enforce this ratio under training set and test set outcome
)

# Scale numerical features --> scaling parameters
# scaling is needed js incase every feature has its own mean and sd
scaler = StandardScaler()


#transform() vs fit_transform() 
# training -> fit scalar -> learns mean and sd -> transform training
# test -> uses same mean / sd -> transform test (we are using the mean and sd from the training data)
X_train_scaled = scaler.fit_transform(X_train) #fit learns things like mean and sd
X_test_scaled = scaler.transform(X_test)




# Create models
logistic_model = LogisticRegression()
decision_tree_model = DecisionTreeClassifier(
    random_state=42
)
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train models, this part adds the weights
logistic_model.fit(X_train_scaled, y_train)
decision_tree_model.fit(X_train_scaled, y_train)
random_forest_model.fit(X_train_scaled, y_train)

# Make predictions
logistic_pred = logistic_model.predict(X_test_scaled)
decision_tree_pred = decision_tree_model.predict(X_test_scaled)
random_forest_pred = random_forest_model.predict(X_test_scaled)

# Evaluate all 3 models (actual ans vs model prediction)

models = {
    "Logistic Regression": logistic_pred,
    "Decision Tree": decision_tree_pred,
    "Random Forest": random_forest_pred
}

for model_name, predictions in models.items():

    print(f"\n--- {model_name} ---")

    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Precision:", precision_score(y_test, predictions))
    print("Recall:", recall_score(y_test, predictions))
    print("F1 Score:", f1_score(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))