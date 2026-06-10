import pandas as pd
import numpy as np

def build_features(df):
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
    dfX = pd.get_dummies(dfX, columns = ["ORIGIN"])
    dfX = pd.get_dummies(dfX, columns = ["DEST"])
    
    dfX['dep_hour_sin'] = np.sin(2 * np.pi * dfX['dep_hour'] / 24)
    dfX['dep_hour_cos'] = np.cos(2 * np.pi * dfX['dep_hour'] / 24)
    dfX = dfX.drop('dep_hour', axis=1)

    return (dfX, df["is_delayed"])