
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

# 1. Load the data
df = pd.read_csv("data/creditcard.csv")
print("Data loaded:", df.shape)

# 2. Split into features (X) and label (y)
X = df.drop("Class", axis=1)    
y = df["Class"]                 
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
# scale_pos_weight = (number of normal) / (number of fraud)
scale = (y_train == 0).sum() / (y_train == 1).sum()
print("Scale pos weight:", scale)

# 5. Train the XGBoost model
model = XGBClassifier(
    scale_pos_weight=scale,     # pay MORE attention to the rare fraud class
    eval_metric="aucpr",        # use PR-AUC (good for imbalanced data)
    random_state=42
)
model.fit(X_train, y_train)     # the model LEARNS the fraud patterns
print("Model trained!")

# 6. Make predictions on the TEST set (data the model never saw)
y_pred = model.predict(X_test)                    # predicted labels (0 or 1)
y_pred_proba = model.predict_proba(X_test)[:, 1]  # predicted fraud probability

# 7. Evaluate with the RIGHT metrics (not accuracy!)
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, y_pred_proba))
print("PR-AUC:", average_precision_score(y_test, y_pred_proba))