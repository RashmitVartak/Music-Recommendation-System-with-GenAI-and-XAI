"""Download only required private datasets that are absent locally."""
import os
from pathlib import Path
from huggingface_hub import hf_hub_download
from app.config import BASE_DIR

HF_FILES = (
    "processed/merged_dataset.csv",
    "triplets_file.csv",
)

import os

def get_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    try:
        import streamlit as st
        return st.secrets.get("HF_TOKEN")
    except Exception:
        return None


def ensure_datasets():
    dataset_dir = BASE_DIR / "datasets"
    missing = [name for name in HF_FILES if not (dataset_dir / name).is_file() or (dataset_dir / name).stat().st_size == 0]
    if not missing:
        return

    repo_id = os.getenv("HF_DATASET_REPO", "RashmitVartak/music-recommendation-datasets")
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing. Link the Render environment group to the web service.")

    for name in missing:
        print(f"Downloading required dataset: {name}", flush=True)
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=name,
                repo_type="dataset",
                token=token,
                local_dir=dataset_dir,
            )
        except Exception as exc:
            raise RuntimeError(f"Could not download {name} from private Hugging Face repository {repo_id}") from exc
        target = dataset_dir / name
        if not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError(f"Dataset download did not produce a valid file: {target}")
