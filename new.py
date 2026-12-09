import pandas as pd
df=pd.read_csv(r"D:\Fraud_Detection\fake_transactions.csv")

# df['isFraud'].value_counts()
print(df.columns)