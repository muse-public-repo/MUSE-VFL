import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Load the raw data
df = pd.read_csv("Base.csv")
categorical_features = ['payment_type', 'employment_status', 'housing_status', 'source', 'device_os']

# Normalize continuous and discrete columns
df_continuous = df.drop(columns=["fraud_bool"] + categorical_features).copy()
continuous_columns = df_continuous.columns.tolist()
df_continuous = df_continuous.values.astype("float32")
scaler = StandardScaler()
scaler.fit(df_continuous)
X_scaled = scaler.transform(df_continuous)
df_continuous = pd.DataFrame(X_scaled, columns=continuous_columns)

# One-hot encode the categorical columns
df_categorical = pd.get_dummies(df[categorical_features], drop_first=True, dtype=float)

# Labels
df_labels = df["fraud_bool"].copy()

# Consolidate the different processed sub datasets
df_processed = pd.concat([df_continuous, df_categorical, df_labels], axis=1)

# Create and save the training and testing datasets
train_df, test_df = train_test_split(df_processed, test_size=0.2, random_state=42)

# Augment the training dataset with SMOTE
smote = SMOTE(random_state=66, sampling_strategy='auto')
X_resampled, y_resampled = smote.fit_resample(train_df.drop(columns=["fraud_bool"]), train_df["fraud_bool"])


train_df = pd.concat([pd.DataFrame(X_resampled, columns=df_processed.drop(columns=["fraud_bool"]).columns),
                      pd.DataFrame(y_resampled, columns=["fraud_bool"])], axis=1)


# Save dataframes to CSV files
train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)
print(f"training samples: {len(train_df)}, testing samples: {len(test_df)}")
print("features:", len(df_processed.columns)-1)
print("% of 0s in training set:", train_df["fraud_bool"].value_counts(normalize=True)[0]*100)
print("% of 0s in testing set:", test_df["fraud_bool"].value_counts(normalize=True)[0]*100)
