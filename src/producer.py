import pandas as pd
import json
import time
from kafka import KafkaProducer

# 1. Connect to Kafka
producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

# 2. Load some transactions from the dataset
df = pd.read_csv("data/creditcard.csv")

# take a sample to stream (e.g., 100 transactions)
sample = df.sample(100, random_state=42)

print("Starting to stream transactions...")

# 3. Send each transaction to Kafka
for index, row in sample.iterrows():
    # convert the row to a dictionary (the features)
    transaction = row.drop("Class").to_dict()   # drop the answer, send only features
    
    # send it to the "transactions" topic
    producer.send("transactions", value=transaction)
    print(f"Sent transaction {index}")
    
    time.sleep(0.5)   # wait half a second between sends (simulates live traffic)

producer.flush()   # make sure all messages are sent
print("Done streaming!")