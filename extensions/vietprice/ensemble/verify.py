"""Recompute scores from predictions and replay raw rows through the saved winners."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.eval.metrics import compute_point_metrics

from ..paths import PRIOR as root
from .predict import PriceModel


def main():
    rows = []
    for scenario in ["A", "B"]:
        out = root / "final" / scenario
        summary = json.loads((out / "test_summary.json").read_text())
        pred = pd.read_parquet(out / "test_predictions.parquet")
        man = pd.read_parquet(
            root
            / "data/processed/splits"
            / f"scenario_{scenario.lower()}_manifest.parquet"
        )
        assert (
            set(man.loc[man.split == "test", "row_id"]) == set(pred.row_id)
            and pred.row_id.is_unique
        )
        for key, v in compute_point_metrics(pred.y_true, pred.y_pred).items():
            assert np.isclose(v, summary[key]), key
        assert np.isclose(
            pred.y_true.between(pred.q_lo, pred.q_hi).mean(), summary["coverage"]
        )
        sample = pred.sample(n=12, random_state=2026).reset_index(drop=True)
        payload = {}
        for shard, g in sample.groupby(sample.row_id.str[:2]):
            offsets = {int(row.split("_")[1]): row for row in g.row_id}
            start = 0
            for batch in pq.ParquetFile(
                root / "raw" / f"shard_{int(shard):04}.parquet"
            ).iter_batches(batch_size=4000):
                stop = start + len(batch)
                for pos, rid in offsets.items():
                    if start <= pos < stop:
                        payload[rid] = batch.slice(pos - start, 1).to_pylist()[0]
                start = stop
        actual = PriceModel(scenario).predict([payload[r] for r in sample.row_id])
        diff = float(
            np.max(
                np.abs(
                    np.log(actual.to_numpy())
                    - sample[["y_pred", "q_lo", "q_hi"]].to_numpy()
                )
            )
        )
        assert diff < 1e-6, (scenario, diff)
        rows.append(dict(replayed=len(sample), max_log_diff=diff, **summary))
    (root / "outputs/verified.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    print([(r["scenario"], r["max_log_diff"]) for r in rows])


if __name__ == "__main__":
    main()
