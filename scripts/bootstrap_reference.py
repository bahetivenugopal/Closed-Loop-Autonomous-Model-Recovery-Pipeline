"""
Base reference baseline for drift monitoring.

The base reference is the initial model's drift baseline: the last 20% of the rows of the
training dataset (median-imputed like training). It is saved as
monitoring/reference/reference_data.csv, with an integrity hash in reference_metadata.json;
both files are tracked in git and not edited by hand. Promoted models get their own baseline in
monitoring/reference/model_v<N>/, written in the same format by ModelPromoter.

Usage (inside the API container):
    python scripts/bootstrap_reference.py          # recreate the base reference
    python scripts/bootstrap_reference.py verify   # check the integrity hash
"""

import pandas as pd
import json
import logging
from datetime import datetime
from pathlib import Path
import hashlib

logger = logging.getLogger(__name__)


def compute_reference_hash(df: pd.DataFrame) -> str:
    """Compute hash to detect if reference is accidentally modified."""
    # Fixed "\n": to_csv() defaults to os.linesep, so Windows would hash "\r\n" and never match
    csv_string = df.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(csv_string.encode()).hexdigest()


def bootstrap_from_training_data(
    training_data_path: str = "/app/data/cs-training.csv",
    output_dir: str = "/app/monitoring/reference",
):
    """
    Create the base reference from the last 20% of the training dataset's rows.

    The initial model was built on this distribution, and it is available before any
    production traffic exists.
    """
    print("=" * 60)
    print("BOOTSTRAPPING REFERENCE DATA")
    print("=" * 60)

    # Load training data
    df = pd.read_csv(training_data_path)
    print(f"\n1. Loaded training data: {len(df)} rows")

    # Use same preprocessing as training
    df_clean = df.fillna(df.median(numeric_only=True))

    # Use last 20% as reference (mimics test set)
    split_idx = int(len(df_clean) * 0.8)
    reference_data = df_clean.iloc[split_idx:].copy()

    print(f"2. Created reference data: {len(reference_data)} rows")
    print("   (Last 20% of training data)")

    # Compute fingerprint
    reference_hash = compute_reference_hash(reference_data)
    print(f"3. Reference hash: {reference_hash[:16]}...")

    # Create metadata
    metadata = {
        "created_at": datetime.now().isoformat(),
        "source": "training_test_split",
        "num_samples": len(reference_data),
        "num_features": len(reference_data.columns),
        "reference_hash": reference_hash,
        "purpose": "frozen_baseline_for_drift_detection",
        "mutation_policy": "NEVER - reference is immutable",
        "features": reference_data.columns.tolist(),
    }

    # Save reference data
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    reference_file = output_path / "reference_data.csv"
    reference_data.to_csv(reference_file, index=False)
    print(f"\n4. ✅ Saved reference data: {reference_file}")

    # Save metadata
    metadata_file = output_path / "reference_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"5. ✅ Saved metadata: {metadata_file}")

    print("\n" + "=" * 60)
    print("REFERENCE BOOTSTRAPPING COMPLETE")
    print("=" * 60)
    print("\n⚠️  WARNING: Do NOT modify reference_data.csv")
    print("   If it must change, re-run this script and commit both files.")
    print()

    return reference_data, metadata


def verify_reference_integrity(reference_dir: str = "/app/monitoring/reference"):
    """
    Raise if reference_data.csv no longer matches the hash in reference_metadata.json.

    The monitoring job checks every baseline before using it; CI checks the base reference.
    """
    reference_file = Path(reference_dir) / "reference_data.csv"
    metadata_file = Path(reference_dir) / "reference_metadata.json"

    if not reference_file.exists():
        raise FileNotFoundError("Reference data not found. Run bootstrap first.")

    # Load data and metadata
    df = pd.read_csv(reference_file)
    with open(metadata_file) as f:
        metadata = json.load(f)

    # Recompute hash
    current_hash = compute_reference_hash(df)
    expected_hash = metadata["reference_hash"]

    if current_hash != expected_hash:
        raise ValueError(
            f"Reference data integrity check FAILED!\n"
            f"Expected: {expected_hash[:16]}...\n"
            f"Got:      {current_hash[:16]}...\n"
            f"Reference data may have been modified."
        )

    logger.info(f"Reference integrity verified: {reference_dir}")
    return True


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify_reference_integrity()
        print("✅ Reference integrity verified")
    else:
        bootstrap_from_training_data()
