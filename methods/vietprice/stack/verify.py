import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.eval.metrics import compute_point_metrics

from ..paths import PRIOR
from ..paths import STACK as ROOT
from .model import VietPriceStack


def main():
    rows = []
    for scenario in ["A", "B"]:
        path = ROOT / scenario
        pred = pd.read_parquet(path / "predictions.parquet")
        manifest = pd.read_parquet(
            PRIOR
            / "data/processed/splits"
            / f"scenario_{scenario.lower()}_manifest.parquet"
        )
        assert pred.row_id.is_unique and set(pred.row_id) == set(
            manifest.loc[manifest.split == "test", "row_id"]
        )
        metrics = pd.read_csv(path / "test_metrics.csv").set_index("model")
        for name in metrics.index:
            for key, value in compute_point_metrics(pred.y_true, pred[name]).items():
                assert np.isclose(value, metrics.loc[name, key])
        sample = pred.sample(16, random_state=17)
        inputs = {}
        for prefix, group in sample.groupby(sample.row_id.str[:2]):
            positions = {int(r.split("_")[1]): r for r in group.row_id}
            i = 0
            for batch in pq.ParquetFile(
                PRIOR / "raw" / f"shard_{int(prefix):04}.parquet"
            ).iter_batches(batch_size=5000):
                for ix, rid in positions.items():
                    if i <= ix < i + len(batch):
                        inputs[rid] = batch.slice(ix - i, 1).to_pylist()[0]
                i += len(batch)
        got = VietPriceStack(scenario).predict([inputs[r] for r in sample.row_id])
        delta = float(
            np.max(
                np.abs(
                    np.log(got.to_numpy())
                    - sample[["VietPrice-Stack", "q_lo", "q_hi"]].to_numpy()
                )
            )
        )
        assert delta < 1e-5, delta
        # Paired bootstrap resamples districts, preserving the dependence of nearby listings.
        paired = np.abs(pred["VietPrice-Stack"] - pred.y_true) - np.abs(
            pred.incumbent - pred.y_true
        )
        groups = paired.groupby(pred.district_key).agg(["count", "sum"])
        indices = np.random.default_rng(42).integers(
            len(groups), size=(2000, len(groups))
        )
        draws = groups["sum"].to_numpy()[indices].sum(axis=1) / groups[
            "count"
        ].to_numpy()[indices].sum(axis=1)
        rows.append(
            {
                "scenario": scenario,
                "n": len(pred),
                "replayed": len(sample),
                "max_log_diff": delta,
                "delta_mae_log": float(paired.mean()),
                "district_bootstrap_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
        )
    pd.concat(
        [
            pd.read_csv(ROOT / s / "test_metrics.csv").assign(scenario=s)
            for s in ["A", "B"]
        ]
    ).to_csv(ROOT / "benchmark.csv", index=False)
    (ROOT / "verification.json").write_text(json.dumps(rows, indent=2))
    print(rows)


if __name__ == "__main__":
    main()
