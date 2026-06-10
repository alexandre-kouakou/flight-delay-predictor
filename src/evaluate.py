import joblib
from src.data import load_train_val_test
from sklearn.metrics import roc_auc_score
from src.features import build_features
from src.config import MODEL_DIR

model_path = MODEL_DIR / "model_001.pkl"
artifact = joblib.load(model_path)
model = artifact["model"]
expected_columns = artifact["feature_columns"]

_, df_val, _ = load_train_val_test()

X_val, y_val = build_features(df_val)

X_val = X_val.reindex(columns = expected_columns, fill_value = 0)

y_preds = model.predict_proba(X_val)[:, 1]

val_auc = roc_auc_score(y_val, y_preds)
print(f"Val AUC: {val_auc:.4f}")