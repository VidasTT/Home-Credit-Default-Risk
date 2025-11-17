import pandas as pd
import json


train = pd.read_csv('home-credit-default-risk/application_train.csv')
additional_features = pd.read_csv('final_features.csv')

# === 2️⃣ Apply your cleaning function ===
def cleaning(df):
    """Feature engineering and cleaning."""
    df['CREDIT_INCOME_PERCENT'] = df['AMT_INCOME_TOTAL'] / df['AMT_CREDIT']
    df['ANNUITY_INCOME_PERCENT'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    df['CREDIT_TERM'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']
    df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / df['CNT_FAM_MEMBERS']
    df['CREDIT_COND'] = df['AMT_GOODS_PRICE'] / df['AMT_CREDIT']

    df = df.merge(additional_features, on='SK_ID_CURR', how='left')
    return df

train = cleaning(train)
print(f" Train shape after preprocessing: {train.shape}")

# === 3️⃣ Pick one example row ===
example_row = train.iloc[81].drop(labels=["TARGET", "SK_ID_CURR"], errors="ignore")

# === 4️⃣ Convert to JSON ===
json_data = example_row.to_dict()
with open("sample_input.json", "w") as f:
    json.dump(json_data, f, indent=4)

print(" Saved sample input to: sample_input.json")
#print(json_data)