import json
import numpy as np
from kafka import KafkaConsumer
from xgboost import XGBClassifier
from validation import validate_transaction

# 1. Load the trained model
model = XGBClassifier()
model.load_model("models/fraud_model.json")
print("Model loaded.")

# 2. Connect to Kafka and subscribe to the "transactions" topic
consumer = KafkaConsumer(
    "transactions",
    bootstrap_servers="localhost:9092",
    value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    auto_offset_reset="earliest"
)
print("Consumer started. Waiting for transactions...\n")

# 3. Read each transaction and score it in real-time
for message in consumer:
    transaction = message.value
    
    # VALIDATE before scoring (NEW)
    if not validate_transaction(transaction):
        print(f"⚠️  REJECTED: invalid transaction (failed validation)")
        continue   # skip this one, don't score it
    
    # valid → score it
    features = np.array(list(transaction.values())).reshape(1, -1)
    fraud_prob = float(model.predict_proba(features)[0][1])
    is_fraud = fraud_prob >= 0.5
    
    if is_fraud:
        print(f"🚨 FRAUD detected! probability: {fraud_prob:.3f}")
    else:
        print(f"✅ Normal transaction. probability: {fraud_prob:.3f}")