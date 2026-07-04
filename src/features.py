import pandas as pd
import numpy as np

def compute_train_stats(df):
    """
    Compute training statistics for the model.
    """
    overall_delay_rate = df["is_delayed"].mean()
    origin_delay_rate = df.groupby("ORIGIN")["is_delayed"].mean()
    dest_delay_rate = df.groupby("DEST")["is_delayed"].mean()
    return {
        "origin_delay_rate": origin_delay_rate,
        "dest_delay_rate": dest_delay_rate,
        "fallback": overall_delay_rate
    }

def build_features(df, train_stats = None):
    """
    Build feature matrix for delay prediction.

    Engineers:
    - Carrier (one-hot from OP_UNIQUE_CARRIER)
    - Day of week (one-hot)
    - Hour of day (cyclical sin/cos encoding)
    - is_weekend flag

    Parameters
    ----------
    df : DataFrame
        Output of load_data — must contain CRS_DEP_TIME, DAY_OF_WEEK,
        OP_UNIQUE_CARRIER, and is_delayed.

    Returns
    -------
    (X, y) : tuple of (DataFrame, Series)
        X has one row per flight with the engineered features.
        y is is_delayed.
    """
    df = df.copy()

    df["dep_hour"] = df["CRS_DEP_TIME"] // 100
    dfX = df[["DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "dep_hour", "ORIGIN", "DEST"]].copy()

    dfX['is_weekend'] = dfX['DAY_OF_WEEK'].isin([6, 7]).astype(int)

    dfX = pd.get_dummies(dfX, columns = ["OP_UNIQUE_CARRIER"])
    dfX = pd.get_dummies(dfX, columns = ["DAY_OF_WEEK"], prefix = "DOW")
    dfX["origin_delay_rate"] = dfX["ORIGIN"].map(train_stats["origin_delay_rate"]).fillna(train_stats["fallback"])
    dfX["dest_delay_rate"] = dfX["DEST"].map(train_stats["dest_delay_rate"]).fillna(train_stats["fallback"])
    
    dfX['dep_hour_sin'] = np.sin(2 * np.pi * dfX['dep_hour'] / 24)
    dfX['dep_hour_cos'] = np.cos(2 * np.pi * dfX['dep_hour'] / 24)
    dfX = dfX.drop('dep_hour', axis = 1)
    dfX = dfX.drop('ORIGIN', axis = 1)
    dfX = dfX.drop('DEST', axis = 1)

    return (dfX, df["is_delayed"])