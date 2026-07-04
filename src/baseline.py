def fit_baseline(df_train):
    """
    Returns a dict mapping (carrier, origin) -> training delay rate,
    plus the overall training rate as a fallback.
    """
    rates = df_train.groupby(["OP_UNIQUE_CARRIER", "ORIGIN"])["is_delayed"].mean()
    overall_rate = df_train["is_delayed"].mean()
    return {"rates": rates, "fallback": overall_rate}

def predict_baseline(baseline, df):
    """
    Given the fitted baseline and a DataFrame, returns predicted probabilities.
    """
    predictions = df.merge(
        baseline["rates"].rename("baseline_proba").reset_index(),
        on = ["OP_UNIQUE_CARRIER", "ORIGIN"],
        how = "left",
    )["baseline_proba"]
    return predictions.fillna(baseline["fallback"])