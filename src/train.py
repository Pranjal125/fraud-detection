import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
import mlflow
import mlflow.xgboost

# 1. Load the data
df = pd.read_csv("data/creditcard.csv")
print("Data loaded:", df.shape)

# 2. Split into features (X) and label (y)
X = df.drop("Class", axis=1)    # everything EXCEPT Class = the features
y = df["Class"]                  # just Class = the label (what we predict)
print("Features:", X.shape, "Label:", y.shape)

# 3. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,          # 20% for testing, 80% for training
    random_state=42,        # makes the split reproducible
    stratify=y              # keep the same fraud ratio in both sets
)
print("Train size:", X_train.shape, "Test size:", X_test.shape)

# 4. Calculate the imbalance weight
scale = (y_train == 0).sum() / (y_train == 1).sum()
print("Scale pos weight:", scale)

# 5. Train + evaluate inside an MLflow run (tracks everything)
with mlflow.start_run():
    # log the parameters (settings used)
    mlflow.log_param("scale_pos_weight", scale)
    mlflow.log_param("eval_metric", "aucpr")
    mlflow.log_param("model_type", "XGBClassifier")

    # train the model
    model = XGBClassifier(
        scale_pos_weight=scale,     # pay MORE attention to the rare fraud class
        eval_metric="aucpr",        # use PR-AUC (good for imbalanced data)
        random_state=42
    )
    model.fit(X_train, y_train)     # the model LEARNS the fraud patterns
    print("Model trained!")

    # make predictions on the test set (unseen data)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # calculate metrics
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)

    # log the metrics to MLflow
    mlflow.log_metric("roc_auc", roc_auc)
    mlflow.log_metric("pr_auc", pr_auc)

    # save the trained model to MLflow
    mlflow.xgboost.log_model(model, "model")
    # also save the model to a file for the API to load
    model.save_model("models/fraud_model.json")
    print("Model saved to models/fraud_model.json")

    # print the results
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc)
    print("PR-AUC:", pr_auc)

    print("\nMLflow run complete — metrics and model logged!")