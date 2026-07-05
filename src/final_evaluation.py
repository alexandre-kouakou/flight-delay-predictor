import joblib
from src.data import load_train_val_test
from sklearn.metrics import roc_auc_score
from src.baseline import fit_baseline, predict_baseline
from src.features import build_features
from src.config import MODEL_DIR, FINAL_RUN_ID

if __name__ == "__main__":
    model_path = MODEL_DIR / f"model_{FINAL_RUN_ID:03d}.pkl"
    artifact = joblib.load(model_path)
    model = artifact["model"]
    expected_columns = artifact["feature_columns"]

    df_train, _, df_test = load_train_val_test()

    X_test, y_test = build_features(df_test)

    X_test = X_test.reindex(columns = expected_columns, fill_value = 0)

    y_preds = model.predict_proba(X_test)[:, 1]

    test_auc = roc_auc_score(y_test, y_preds)
    print(f"Test AUC: {test_auc:.4f}")

    baseline = fit_baseline(df_train)
    baseline_preds = predict_baseline(baseline, df_test)
    baseline_test_auc = roc_auc_score(df_test["is_delayed"], baseline_preds)
    print(f"Baseline Test AUC: {baseline_test_auc:.4f}")