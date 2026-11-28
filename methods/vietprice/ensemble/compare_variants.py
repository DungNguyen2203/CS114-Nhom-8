"""Replay the frozen seed-42 variants on the final test IDs."""

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRegressor

from src.eval.metrics import compute_point_metrics
from src.features.tabular_features import CATEGORICAL_COLS, FLAG_COLS, NUMERIC_BASE_COLS

from ..paths import PRIOR as root
from .features import design, offset


def main():
    specs = [
        ("M4_total", "total", False),
        ("M4_unit", "unit", False),
        ("M4_unit_plus", "unit", True),
        ("M4_reference_plus", "reference", True),
    ]
    records = []
    tests = {
        s: pd.read_parquet(root / "final" / s / "test_predictions.parquet")
        for s in ["A", "B"]
    }
    ids = set.union(*(set(t.row_id) for t in tests.values()))
    cols = list(
        dict.fromkeys(
            [
                "row_id",
                "text_masked",
                "y_true",
                *CATEGORICAL_COLS,
                *FLAG_COLS,
                *NUMERIC_BASE_COLS,
            ]
        )
    )
    pieces = []
    for batch in pq.ParquetFile(root / "data/processed/clean.parquet").iter_batches(
        batch_size=20000, columns=cols
    ):
        frame = batch.to_pandas()
        pieces.append(frame.loc[frame.row_id.isin(ids)])
    clean = pd.concat(pieces).set_index("row_id")
    for scenario, test in tests.items():
        modeldir = root / "models" / scenario
        frame = clean.loc[test.row_id].reset_index()
        np.testing.assert_array_equal(frame.y_true, test.y_true)
        tab, text = joblib.load(modeldir / "transformers.joblib")
        ref = joblib.load(modeldir / "reference.joblib")
        sparse = text.transform_sparse(frame.text_masked.tolist())
        svd = text.svd.transform(sparse)
        linear = joblib.load(modeldir / "ridge_unit.joblib").predict(sparse) + np.log(
            frame.area.to_numpy()
        )
        matrices = {flag: design(frame, tab, svd, flag)[0] for flag in [False, True]}

        def record(name, pred, scenario=scenario, truth=frame.y_true):
            records.append(
                dict(
                    scenario=scenario,
                    model=name,
                    **compute_point_metrics(truth, pred),
                )
            )

        for name, target, extra in specs:
            pred = CatBoostRegressor().load_model(
                str(modeldir / f"{name}_42.cbm")
            ).predict(matrices[extra], thread_count=4) + offset(frame, target, ref)
            if name == "M4_total":
                np.testing.assert_allclose(pred, test.baseline_M4, rtol=0, atol=1e-10)
            record(name, pred)
            record(name + "_ridge25", 0.75 * pred + 0.25 * linear)
        record("ridge_unit", linear)
        record("final_selected_on_validation", test.y_pred)
    result = pd.DataFrame(records)
    result.to_csv(root / "final/test_variant_benchmark.csv", index=False)
    print(
        result[["scenario", "model", "MAE_log", "within_20_pct"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
