import pandas as pd
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("./default_of_credit_card_clients.csv")
X_all = df.drop(columns=["Y", "ID"]).values.astype("float32")
y_all = df["Y"].values.astype("float32").reshape(-1, 1)
scaler = StandardScaler()
scaler.fit(X_all)
X_scaled = scaler.transform(X_all)

feature_names = df.drop(columns=["ID", "Y"]).columns.tolist()
df_scaled = pd.DataFrame(X_scaled, columns=feature_names)
df_scaled["Y"] = y_all  # add label
df_scaled.to_csv("credit_scaled.csv", index=False)
