import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.eval.metrics import compute_point_metrics

from ..paths import HYBRID as ROOT
from ..paths import PRIOR
from .hybrid import Hybrid


def main():
    records = []
    for sc in ["A", "B"]:
        d = ROOT / sc
        p = pd.read_parquet(d / "predictions.parquet")
        m = pd.read_csv(d / "metrics.csv").set_index("model")
        test = pd.read_parquet(
            PRIOR / "data/processed/splits" / f"scenario_{sc.lower()}_manifest.parquet"
        )
        assert (
            set(test.loc[test.split == "test", "row_id"]) == set(p.row_id)
            and p.row_id.is_unique
        )
        for name in m.index:
            for k, v in compute_point_metrics(p.y_true, p[name]).items():
                assert np.isclose(v, m.loc[name, k])
        sample = p.sample(20, random_state=114)
        listings = {}
        for shard, g in sample.groupby(sample.row_id.str[:2]):
            positions = {int(r.split("_")[1]): r for r in g.row_id}
            offset = 0
            for batch in pq.ParquetFile(
                PRIOR / "raw" / f"shard_{int(shard):04}.parquet"
            ).iter_batches(batch_size=4096):
                for idx, rid in positions.items():
                    if offset <= idx < offset + len(batch):
                        listings[rid] = batch.slice(idx - offset, 1).to_pylist()[0]
                offset += len(batch)
        pred = Hybrid(sc).predict([listings[r] for r in sample.row_id])
        error = np.max(
            np.abs(
                np.log(pred.to_numpy())
                - sample[["VietPrice-Hybrid", "q_lo", "q_hi"]].to_numpy()
            )
        )
        assert error < 1e-5, error
        results = {}
        for base in ["M4", "previous", "VietPrice-Stack"]:
            delta = np.abs(p["VietPrice-Hybrid"] - p.y_true) - np.abs(
                p[base] - p.y_true
            )
            g = delta.groupby(p.district_key).agg(["sum", "count"])
            idx = np.random.default_rng(42).integers(len(g), size=(2000, len(g)))
            ci = np.quantile(
                g["sum"].to_numpy()[idx].sum(axis=1)
                / g["count"].to_numpy()[idx].sum(axis=1),
                [0.025, 0.975],
            )
            results[base] = {"delta": float(delta.mean()), "ci95": ci.tolist()}
        records.append(
            {
                "scenario": sc,
                "n": len(p),
                "replayed": len(pred),
                "max_log_diff": float(error),
                "paired_district_bootstrap": results,
            }
        )
    pd.concat([pd.read_csv(ROOT / sc / "metrics.csv") for sc in ["A", "B"]]).to_csv(
        ROOT / "benchmark.csv", index=False
    )
    (ROOT / "verification.json").write_text(json.dumps(records, indent=2))
    print(records)


if __name__ == "__main__":
    main()
