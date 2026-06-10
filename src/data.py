import pandas as pd
from src.config import DATA_RAW, DELAY_THRESHOLD_MINUTES, COLUMNS_DROPPED, TRAIN_MONTHS, VAL_MONTHS, TEST_MONTHS

def load_data(months):
    """
    Load multiple CSV files and concatenate them into one DataFrame. 
    Drop columns "CANCELLED" and "DIVERTED" and NAs from "DEP_DELAY_NEW" column.
    Create new column "is_delayed" from "DEP_DELAY_NEW" greater than 15 minutes.
    
    Parameters:
    file_path (list): List of file paths to CSV files
    
    Returns:
    pd.DataFrame: Concatenated DataFrame containing data from all files
    """
    dfs = []
    file_path = []
    month_names = {1: "Jan", 2: "Fev", 3: "March"}

    for month in months:
        file_name = f"Reporting_Carrier_On_Time_Performance_{month_names[month]}_2024.csv"
        file_path.append(DATA_RAW / file_name)

    for file in file_path:
        df = pd.read_csv(file)
        dfs.append(df)
    
    df = pd.concat(dfs)

    df = df.drop(columns = COLUMNS_DROPPED)

    df = df.dropna(subset = ["DEP_DELAY_NEW"])

    df["is_delayed"] = (df["DEP_DELAY_NEW"] > DELAY_THRESHOLD_MINUTES).astype(int)

    return df

def load_train_val_test():
    """
    Returns: train_df, val_df, test_df.
    
    Train: January (full month)
    Val:   February (full month)
    Test:  March (full month) — do not touch except for final evaluation.
    """
    train_df = load_data(TRAIN_MONTHS)
    val_df = load_data(VAL_MONTHS)
    test_df = load_data(TEST_MONTHS)

    return train_df, val_df, test_df