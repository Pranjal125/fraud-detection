Phase 1 Goal

Get a fraud dataset → train an XGBoost model → track it with MLflow → serve it via FastAPI → simple dashboard.

data/ → the fraud dataset (raw CSVs)
notebooks/ → Jupyter notebooks for exploring the data
src/ → the actual Python code (training, API)
models/ → where the trained model gets saved

This dataset has ~284k credit card transactions. Each has: Time (when), V1-V28 (anonymized features hidden for privacy via PCA), Amount (dollar value), and Class (the answer: 0 = normal, 1 = fraud). We use Time, V1-V28, and Amount as features to predict Class (fraud or not) — a binary classification problem. Fraud is very rare (~0.17%), which is the key challenge.


train,py
X = all columns except Class (Time, V1-V28, Amount) → the features (inputs the model looks at)
y = just the Class column → the label (the answer: fraud or not)
df.drop("Class", axis=1) → "give me the dataframe without the Class column"

The key parameters
test_size=0.2 → 20% goes to testing, 80% to training (a standard split)
random_state=42 → makes the random split reproducible (you get the same split every time you run — important for consistent results)
stratify=y → crucial for imbalanced data! It ensures both the train and test sets have the same fraud ratio (0.17%). Without this, the tiny fraud cases might randomly all land in one set, leaving the other with almost none. Stratify keeps the balance even.

after dividing the data into 80-20 train-test 
(venv) pranjalmahajan@Pranjals-MacBook-Air fraud-detection % python src/train.py
Data loaded: (284807, 31)
Features: (284807, 30) Label: (284807,)
Train size: (227845, 30) Test size: (56962, 30)