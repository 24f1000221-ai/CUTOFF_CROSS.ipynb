import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

# =====================================================
# LOAD DATA
# =====================================================
train = pd.read_csv('/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/train.csv')
test = pd.read_csv('/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/test.csv')

try:
    meta = pd.read_csv('/kaggle/input/competitions/heavy-equipment-selling-price-prediction-challenge/metaData.csv')
    print("Metadata Loaded:", meta.shape)

    common_cols = list(set(train.columns).intersection(set(meta.columns)))

    for key in ['ProductConfigID', 'AssetID']:
        if key in common_cols:
            train = train.merge(meta, on=key, how='left')
            test = test.merge(meta, on=key, how='left')
            print(f"Merged on {key}")

except Exception as e:
    print("Metadata merge skipped:", e)

TARGET = "TargetValue"
ID = "TransactionID"

# =====================================================
# DATE FEATURES
# =====================================================
for df in [train, test]:

    if 'TransactionDate' in df.columns:

        df['TransactionDate'] = pd.to_datetime(df['TransactionDate'])

        df['Year'] = df['TransactionDate'].dt.year
        df['Month'] = df['TransactionDate'].dt.month
        df['Day'] = df['TransactionDate'].dt.day
        df['DayOfWeek'] = df['TransactionDate'].dt.dayofweek
        df['Quarter'] = df['TransactionDate'].dt.quarter

        if 'ManufactureYear' in df.columns:

            df['ManufactureYear'] = df['ManufactureYear'].replace(1001, np.nan)

            df['MachineAge'] = (
                df['Year'] - df['ManufactureYear']
            )

            df['MachineAge'] = df['MachineAge'].clip(lower=0)

            df['AgeSquared'] = df['MachineAge'] ** 2

            df['AgeBucket'] = pd.cut(
                df['MachineAge'],
                bins=[-1, 2, 5, 10, 20, 40, 100],
                labels=False
            )

        if 'OperationalHoursMeter' in df.columns:

            df['LogHours'] = np.log1p(df['OperationalHoursMeter'])

            if 'MachineAge' in df.columns:

                df['HoursPerYear'] = (
                    df['OperationalHoursMeter'] /
                    (df['MachineAge'].fillna(0) + 1)
                )

                df['AgeHourInteraction'] = (
                    df['MachineAge'].fillna(0) *
                    np.log1p(df['OperationalHoursMeter'])
                )

# =====================================================
# FREQUENCY ENCODING
# =====================================================
freq_cols = [
    'AssetID',
    'ProductConfigID',
    'VendorPartnerID',
    'DataOriginCode'
]

for col in freq_cols:

    if col in train.columns:

        freq = train[col].astype(str).value_counts()

        train[col + '_freq'] = (
            train[col].astype(str).map(freq)
        )

        test[col + '_freq'] = (
            test[col].astype(str).map(freq).fillna(0)
        )

# =====================================================
# TARGET
# =====================================================
y = np.log1p(train[TARGET])

X = train.drop(columns=[TARGET, ID], errors='ignore')
X_test = test.drop(columns=[ID], errors='ignore')

# =====================================================
# CATEGORICAL DETECTION
# =====================================================
cat_cols = []

for col in X.columns:

    if X[col].dtype == 'object':
        cat_cols.append(col)

    elif X[col].nunique(dropna=False) < 200:
        cat_cols.append(col)

for col in cat_cols:

    X[col] = X[col].astype(str)

    if col in X_test.columns:
        X_test[col] = X_test[col].astype(str)

# =====================================================
# FILL MISSING NUMERICS
# =====================================================
for col in X.columns:

    if col not in cat_cols:

        med = X[col].median()

        X[col] = X[col].fillna(med)

        if col in X_test.columns:
            X_test[col] = X_test[col].fillna(med)

# =====================================================
# VALIDATION
# =====================================================
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# CATBOOST
# =====================================================
model = CatBoostRegressor(
    iterations=12000,
    learning_rate=0.03,
    depth=10,
    loss_function='RMSE',
    eval_metric='RMSE',
    random_seed=42,
    thread_count=-1,
    verbose=100
)

model.fit(
    X_train,
    y_train,
    cat_features=cat_cols,
    eval_set=(X_valid, y_valid),
    use_best_model=True,
    early_stopping_rounds=300
)

# =====================================================
# PREDICT
# =====================================================
pred_log = model.predict(X_test)

pred = np.expm1(pred_log)

pred = np.maximum(pred, 0)

# =====================================================
# SUBMISSION
# =====================================================
submission = pd.DataFrame({
    ID: test[ID],
    TARGET: pred
})

submission.to_csv("submission.csv", index=False)

print("\nBest Iteration:", model.get_best_iteration())
print("Best Validation Score:", model.get_best_score())
print("\nsubmission.csv saved successfully")
print(submission.head())
