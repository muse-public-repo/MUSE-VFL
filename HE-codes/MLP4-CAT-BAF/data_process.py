import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
df = pd.read_csv("Base.csv")
columns_to_encode = ['payment_type', 'employment_status', 'housing_status', 'source', 'device_os']
category_maps = {}
for col in columns_to_encode:
    codes, uniques = pd.factorize(df[col])
    df[col] = codes + 1  
    category_maps[col] = {v: i + 1 for i, v in enumerate(uniques)}

X_all = df.drop(columns=["fraud_bool"]).values.astype("float32")
y_all = df["fraud_bool"].values.astype("float32").reshape(-1, 1)
scaler = StandardScaler()
scaler.fit(X_all)
X_scaled = scaler.transform(X_all)
feature_names = df.drop(columns=["fraud_bool"]).columns.tolist()
df_scaled = pd.DataFrame(X_scaled, columns=feature_names)
df_scaled["fraud_bool"] = y_all  # add label
train_df, test_df = train_test_split(df_scaled, test_size=0.2, random_state=42)
train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)
print(f"samples of training: {len(train_df)}, samples of testing: {len(test_df)}")