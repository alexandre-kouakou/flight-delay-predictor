from src.data import load_train_val_test
from src.features import build_features
from src.config import RANDOM_SEED, MODEL_DIR
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from src.baseline import fit_baseline, predict_baseline
from src.experiments import log_experiment
import joblib

FEATURES_LABEL = "carrier_ohe+dow_ohe+hour_sin/hour_cos+is_weekend"

if __name__ == "__main__":
    df_train, df_val, _  = load_train_val_test()

    X_train, y_train = build_features(df_train)

    model = RandomForestClassifier(
        n_estimators = 100, 
        random_state = RANDOM_SEED,
        n_jobs = -1
    )
    model.fit(X_train, y_train)

    y_preds = model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, y_preds)

    X_val, y_val = build_features(df_val)
    X_val = X_val.reindex(columns = X_train.columns, fill_value = 0)  # column alignment
    val_preds = model.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_preds)

    baseline = fit_baseline(df_train)
    baseline_preds = predict_baseline(baseline, df_val)
    baseline_val_auc = roc_auc_score(df_val["is_delayed"], baseline_preds)

    run_id = log_experiment(
        features_used = FEATURES_LABEL,
        model_type = "RandomForestClassifier_n100",
        train_auc = train_auc,
        val_auc = val_auc,
        baseline_val_auc = baseline_val_auc,
        notes = "model swap: LR → RF on Row 001 features to test if interactions matter"
    )

    artifact = {
        "model": model,
        "feature_columns": list(X_train.columns),
        "run_id": run_id,
        "features_used_label": FEATURES_LABEL,
    }

    model_path = MODEL_DIR / f"model_{run_id:03d}.pkl"
    joblib.dump(artifact, model_path, compress = 3)

    print(f"Run {run_id}: val AUC = {val_auc:.4f} | baseline = {baseline_val_auc:.4f}")