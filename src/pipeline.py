"""Prefect flow: generate versioned data, build feature store, train and evaluate."""
from prefect import flow, task
from pathlib import Path
import pandas as pd
from .generate_data import main as generate
from .features import save_feature_store
from .train import main as train

ROOT = Path(__file__).resolve().parents[1]


@task(name="generate-versioned-datasets", retries=1)
def generate_datasets():
    generate()
    return [str(ROOT / "data" / "V1.csv"), str(ROOT / "data" / "V2.csv")]


@task(name="build-reusable-feature-store")
def build_store(paths):
    frames = [pd.read_csv(path) for path in paths]
    combined = pd.concat(frames, ignore_index=True)
    path = save_feature_store(combined)
    return str(path)


@task(name="train-compare-register-and-evaluate")
def train_and_evaluate():
    train()
    return str(ROOT / "artifacts" / "training_summary.json")


@flow(name="precision-irrigation-mlops-pipeline", log_prints=True)
def irrigation_pipeline():
    dataset_paths = generate_datasets()
    store_path = build_store(dataset_paths)
    summary_path = train_and_evaluate()
    print(f"Feature store: {store_path}")
    print(f"Training summary: {summary_path}")
    return summary_path


if __name__ == "__main__":
    irrigation_pipeline()
