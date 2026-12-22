"""Build and persist the Day 08 preprocessing pipeline."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from sensorsight.pipeline import NUMERIC_COLUMNS, CATEGORICAL_COLUMNS, build_preprocessing_pipeline


def main():
    """Split by UDI, fit on training rows, and save artifacts."""
    df = pd.read_csv(ROOT / "data/processed/ai4i2020_clean.csv").set_index("UDI", drop=False)
    y = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].any(axis=1).astype(int)
    split_dir = ROOT / "data/processed/splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    names = ("train", "validation", "test")
    existing = [(split_dir / f"{name}.csv").exists() for name in names]
    if any(existing) and not all(existing):
        raise ValueError("Incomplete saved split. Restore all three UDI files before running.")
    if all(existing):
        splits = {name: pd.read_csv(split_dir / f"{name}.csv")["UDI"].to_numpy() for name in names}
    else:
        train, temp = train_test_split(df.index.to_numpy(), test_size=0.30, stratify=y, random_state=808)
        val, test = train_test_split(temp, test_size=0.5, stratify=y.loc[temp], random_state=808)
        splits = {"train": train, "validation": val, "test": test}
    all_ids = np.concatenate(list(splits.values()))
    if not df.index.is_unique or len(all_ids) != len(df) or len(np.unique(all_ids)) != len(df) or set(all_ids) != set(df.index):
        raise ValueError("Split identifiers must cover the dataset exactly once.")
    train, val, test = (splits[name] for name in names)
    for name, ids in splits.items():
        pd.DataFrame({"UDI": ids}).to_csv(split_dir / f"{name}.csv", index=False)

    features = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    pipeline = build_preprocessing_pipeline(NUMERIC_COLUMNS, CATEGORICAL_COLUMNS)
    X_train = pipeline.fit_transform(df.loc[train, features])
    X_val = pipeline.transform(df.loc[val, features])
    X_test = pipeline.transform(df.loc[test, features])
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    joblib.dump(pipeline, models / "preprocessing_pipeline.joblib")
    n = len(NUMERIC_COLUMNS)
    torque = df.loc[train, ["Torque [Nm]"]]
    standard = StandardScaler().fit_transform(torque)
    minmax = MinMaxScaler().fit_transform(torque)
    lines = ["SensorSight Day 08 preprocessing", "Target: any positive TWF/HDF/PWF/OSF/RNF flag",
             "Approximate 70/15/15 split. Saved identifiers are UDI values.",
             "Saved splits are reused; new splits use stratified train_test_split with seed 808."]
    for name, ids in splits.items():
        lines.append(f"{name}: {len(ids)} rows, {int(y.loc[ids].sum())} failures ({y.loc[ids].mean():.2%})")
    lines += [f"Transformed shapes: train={X_train.shape}, validation={X_val.shape}, test={X_test.shape}",
              "Training numeric means after scaling: " + np.array2string(X_train[:, :n].mean(axis=0), precision=4),
              "Training numeric SDs after scaling: " + np.array2string(X_train[:, :n].std(axis=0), precision=4),
              f"Torque before: mean={torque.iloc[:, 0].mean():.4f}, SD={torque.iloc[:, 0].std(ddof=0):.4f}",
              f"StandardScaler: mean={standard.mean():.4f}, SD={standard.std():.4f}, range=[{standard.min():.4f}, {standard.max():.4f}]",
              f"MinMaxScaler: mean={minmax.mean():.4f}, SD={minmax.std():.4f}, range=[{minmax.min():.4f}, {minmax.max():.4f}]",
              "Both comparison scalers and the preprocessing pipeline were fitted on training data only."]
    report = "\n".join(lines) + "\n"
    (ROOT / "reports/day08_summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
