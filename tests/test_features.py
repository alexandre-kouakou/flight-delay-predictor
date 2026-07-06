import pandas as pd
import numpy as np
from src.features import build_features

def test_build_features_shape_and_columns():
    """build_features returns X with expected columns and y aligned to X."""
    # Hand-craft a tiny DataFrame with all required columns
    df = pd.DataFrame({
        "CRS_DEP_TIME": [800, 1830, 545],
        "DAY_OF_WEEK": [1, 5, 6],
        "OP_UNIQUE_CARRIER": ["DL", "AA", "DL"],
        "is_delayed": [0, 1, 0],
    })
    
    X, y = build_features(df)
    
    # Basic shape check
    assert len(X) == len(y) == 3
    
    # Expected engineered columns exist
    assert "is_weekend" in X.columns
    assert "dep_hour_sin" in X.columns
    assert "dep_hour_cos" in X.columns
    assert "OP_UNIQUE_CARRIER_DL" in X.columns
    
    # is_weekend correctness on our hand-crafted data
    # DAY_OF_WEEK = [1, 5, 6] → [False, False, True] → [0, 0, 1]
    assert list(X["is_weekend"]) == [0, 0, 1]
    
    # dep_hour_sin/cos are in valid range
    assert X["dep_hour_sin"].between(-1, 1).all()
    assert X["dep_hour_cos"].between(-1, 1).all()