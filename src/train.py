"""Train, compare and register models. Selection uses validation data only."""
from pathlib import Path
import json
import hashlib
import joblib
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import ParameterGrid
try:
    from .features import INPUTS, TARGET, add_features, save_feature_store, load_features_from_store
except ImportError:
    from features import INPUTS, TARGET, add_features, save_feature_store, load_features_from_store

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DATA = ROOT / "data"


def metrics(y, pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}


def split_data(df):
    # Split was created once using seed 21; preserve locked test set.
    from sklearn.model_selection import train_test_split
    train_val, test = train_test_split(df, test_size=0.20, random_state=21)
    train, val = train_test_split(train_val, test_size=0.25, random_state=21)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_pipeline(feature_names, estimator):
    prep = ColumnTransformer([("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())]), feature_names)], remainder="drop")
    return Pipeline([("preprocessing", prep), ("model", estimator)])


def main():
    ART.mkdir(exist_ok=True)
    if MLFLOW_AVAILABLE:
        tracking_db = ROOT / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
        mlflow.set_registry_uri(f"sqlite:///{tracking_db.as_posix()}")
        mlflow.set_experiment("precision-irrigation-water")
    versions = {"V1": pd.read_csv(DATA / "V1.csv"), "V2": pd.read_csv(DATA / "V2.csv")}
    pooled = pd.concat(list(versions.values()), ignore_index=True)
    feature_store_path = save_feature_store(pooled)

    results = []
    best = None
    best_score = float("inf")
    best_run_id = None
    # Compare feature combinations on V1, V2 and pooled validation splits.
    for dataset_name, df in {**versions, "POOLED": pooled}.items():
        train, val, test = split_data(df)
        for combo in ["basic", "extended"]:
            # Train and validation rows are retrieved from the reusable feature store by ID.
            x_train = load_features_from_store(train["record_id"], combo, feature_store_path)
            x_val = load_features_from_store(val["record_id"], combo, feature_store_path)
            names = list(x_train.columns)
            candidates = [
                ("Ridge", Ridge(alpha=1.0), [{}]),
                ("RandomForest", RandomForestRegressor(random_state=42),
                 list(ParameterGrid({"n_estimators": [100, 160], "max_depth": [None, 12]}))),
                ("GradientBoosting", HistGradientBoostingRegressor(random_state=42),
                 list(ParameterGrid({"learning_rate": [0.05, 0.1], "max_iter": [100, 160]}))),
            ]
            for model_name, estimator, params_list in candidates:
                for params in params_list:
                    model = build_pipeline(names, estimator.set_params(**params))
                    model.fit(x_train, train[TARGET])
                    val_pred = model.predict(x_val)
                    score = metrics(val[TARGET], val_pred)
                    row = {"dataset": dataset_name, "features": combo, "model": model_name,
                           "parameters": json.dumps(params, sort_keys=True), **score}
                    results.append(row)
                    run_id = None
                    if MLFLOW_AVAILABLE:
                        with mlflow.start_run(run_name=f"{dataset_name}-{combo}-{model_name}") as run:
                            mlflow.log_param("dataset_version", dataset_name)
                            mlflow.log_param("feature_set", combo)
                            mlflow.log_param("algorithm", model_name)
                            for k, v in params.items(): mlflow.log_param(k, v)
                            mlflow.log_metrics(score)
                            mlflow.sklearn.log_model(model, artifact_path="model")
                            run_id = run.info.run_id
                    if score["rmse"] < best_score:
                        best_score = score["rmse"]
                        best = (model, dataset_name, combo, model_name, params, train, val, test)
                        best_run_id = run_id

    comparison = pd.DataFrame(results).sort_values("rmse")
    comparison.to_csv(ART / "model_comparison.csv", index=False)
    model, ds, combo, model_name, params, train, val, test = best
    # Register the validation-selected model in the MLflow Model Registry.
    registered_name, registered_version = "MLflow not installed", "not registered"
    if MLFLOW_AVAILABLE and best_run_id:
        model_uri = f"runs:/{best_run_id}/model"
        registered = mlflow.register_model(model_uri, "IrrigationWaterRequirementModel")
        registered_name, registered_version = registered.name, str(registered.version)
        # Wait until the registry reports the version as READY before it is served.
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        client.get_model_version(registered_name, registered_version)
    # Evaluate each locked test split only after model selection is complete.
    evaluation_rows = []
    for version_name, version_df in versions.items():
        _, _, version_test = split_data(version_df)
        version_x = load_features_from_store(version_test["record_id"], combo, feature_store_path)
        version_pred = model.predict(version_x)
        evaluation_rows.append({"dataset": version_name, **metrics(version_test[TARGET], version_pred)})
    pooled_test = split_data(pooled)[2]
    pooled_test_x = load_features_from_store(pooled_test["record_id"], combo, feature_store_path)
    test_pred = model.predict(pooled_test_x)
    test_result = metrics(pooled_test[TARGET], test_pred)
    model_path = ART / "irrigation_model.joblib"
    joblib.dump({"model": model, "feature_set": combo, "input_columns": INPUTS,
                 "selected_dataset": ds, "algorithm": model_name,
                 "dataset_versions": {"V1": 1, "V2": 2}, "model_version": "1.0.0"}, model_path)
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    evaluation_rows.append({"dataset": "POOLED", **test_result})
    pd.DataFrame(evaluation_rows).to_csv(ART / "final_evaluation.csv", index=False)
    summary = {"selected_dataset": ds, "feature_set": combo, "algorithm": model_name,
               "parameters": params, "validation_rmse": best_score, "registered_model_name": registered_name,
               "registered_model_version": registered_version, "locked_test": test_result,
               "evaluation_protocol": "60/20/20 split; validation used for selection; locked test used once after selection",
               "feature_store": "data/feature_store.csv", "model_file": "artifacts/irrigation_model.joblib",
               "model_version": "1.0.0", "model_sha256": model_sha256}
    (ART / "training_summary.json").write_text(json.dumps(summary, indent=2))
    if not MLFLOW_AVAILABLE:
        print("MLflow is not installed; model trained locally. Install requirements.txt to enable tracking and registry.")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
