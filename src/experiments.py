import pandas as pd
from datetime import datetime
from src.config import OUTPUTS

def log_experiment(features_used, model_type, train_auc, val_auc, baseline_val_auc, notes = ""):
    """
    Log experiment results to outputs/experiments.csv with auto-incremented run_id.
    
    Arguments:
        features_used: String describing feature set (e.g., "carrier_ohe+dow_ohe+hour_cyclic")
        model_type: String like "LogisticRegression" or "RandomForest_n100"
        train_auc: Float, AUC on training set
        val_auc: Float, AUC on validation set
        baseline_val_auc: Float, baseline model AUC on validation set
        notes: Optional string for context
    """
    csv_path = OUTPUTS / "experiments.csv"
        
    # Determine run_id
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        next_run_id = int(existing["run_id"].max()) + 1
    else:
        next_run_id = 1
    
    # Create experiment record
    experiment_record = pd.DataFrame([{
        "run_id": next_run_id,
        "timestamp": datetime.now().isoformat(timespec = 'seconds'),
        "features_used": features_used,
        "model_type": model_type,
        "train_auc": train_auc,
        "val_auc": val_auc,
        "baseline_val_auc": baseline_val_auc,
        "notes": notes
    }])
    
    # Append to file
    write_header = not csv_path.exists()
    experiment_record.to_csv(csv_path, mode = "a", header = write_header, index = False)
    
    return next_run_id