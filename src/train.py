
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