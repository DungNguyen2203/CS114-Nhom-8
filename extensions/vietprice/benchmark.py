"""Compare published repository predictions with the improved systems for exactly the same test IDs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import compute_point_metrics

from .paths import RUNS as runs

root = runs / "repo-pipeline-01"


def repo_pred(pred_root, scenario, name):
    return pd.read_parquet(
        pred_root / f"{scenario}_{name}_test_seed42.parquet"
    ).set_index("row_id")


def main(out: Path):
    metrics = root / "outputs/metrics"
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((metrics / "run_summary.json").read_text())
    bundle = json.loads((root / "models/bundle_a/bundle_meta.json").read_text())
    assert (
        bundle["run_id"] == summary["run_id"]
        and bundle["model_id"] == summary["conformal_model_a"]
    )
    all_rows = []
    all_ranks = []
    for scenario in ["A", "B"]:
        suffix = scenario.lower()
        winner = summary["winner_" + suffix]
        interval_model = summary["conformal_model_" + suffix]
        ranks = summary["val_mae_" + suffix]
        assert winner == min(ranks, key=ranks.get)
        for name, mae in ranks.items():
            all_ranks.append(
                {
                    "scenario": scenario,
                    "model": name,
                    "validation_MAE_log": mae,
                    "point_winner": name == winner,
                    "interval_source": name == interval_model,
                }
            )
        pred_root = root / "outputs/predictions"

        base = repo_pred(pred_root, scenario, winner)
        man = pd.read_parquet(
            root / "data/processed/splits" / f"scenario_{suffix}_manifest.parquet"
        )
        man = man.loc[man.split == "test"].set_index("row_id")
        assert set(man.index) == set(base.index)
        man = man.loc[base.index]
        assert (
            base.index.is_unique
            and man.index.is_unique
            and len(base) == len(man) == 25000
        )
        truth = base.y_true.to_numpy()
        np.testing.assert_array_equal(truth, man.y_true)
        models = {"repo_point_winner_" + winner: base.y_pred.to_numpy()}
        if interval_model != winner:
            models["repo_interval_source_" + interval_model] = (
                repo_pred(pred_root, scenario, interval_model)
                .loc[base.index, "y_pred"]
                .to_numpy()
            )
        for label, file, col in [
            (
                "improved_ensemble",
                runs / "improved-01/final" / scenario / "test_predictions.parquet",
                "y_pred",
            ),
            (
                "VietPrice-Stack",
                runs / "vietprice-stack" / scenario / "predictions.parquet",
                "VietPrice-Stack",
            ),
            (
                "VietPrice-Hybrid",
                runs / "vietprice-hybrid" / scenario / "predictions.parquet",
                "VietPrice-Hybrid",
            ),
        ]:
            f = pd.read_parquet(file).set_index("row_id")
            assert f.index.is_unique and set(f.index) == set(base.index)
            f = f.loc[base.index]
            np.testing.assert_array_equal(f.y_true, truth)
            models[label] = f[col].to_numpy()
        baseline = base.y_pred.to_numpy()
        for name, pred in models.items():
            row = compute_point_metrics(truth, pred)
            delta = np.abs(pred - truth) - np.abs(baseline - truth)
            g = (
                pd.Series(delta, index=man.index)
                .groupby(man.district_key)
                .agg(["sum", "count"])
            )
            ix = np.random.default_rng(42).integers(len(g), size=(2000, len(g)))
            ci = np.quantile(
                g["sum"].to_numpy()[ix].sum(axis=1)
                / g["count"].to_numpy()[ix].sum(axis=1),
                [0.025, 0.975],
            )
            all_rows.append(
                dict(
                    scenario=scenario,
                    model=name,
                    baseline=winner,
                    **row,
                    delta_MAE_log=delta.mean(),
                    delta_ci_low=ci[0],
                    delta_ci_high=ci[1],
                )
            )
    pd.DataFrame(all_rows).to_csv(out / "benchmark.csv", index=False)
    pd.DataFrame(all_ranks).to_csv(out / "repo_validation.csv", index=False)
    variants = pd.read_csv(runs / "improved-01/final/test_variant_benchmark.csv")
    base_scores = (
        pd.DataFrame(all_rows).groupby("scenario", sort=False).first()["MAE_log"]
    )
    variants["baseline_MAE_log"] = variants.scenario.map(base_scores)
    variants["delta_MAE_log"] = variants.MAE_log - variants.baseline_MAE_log
    variants.to_csv(out / "earlier_variants.csv", index=False)
    print(
        pd.DataFrame(all_rows)[
            [
                "scenario",
                "model",
                "MAE_log",
                "MdAPE_pct",
                "within_10_pct",
                "within_20_pct",
            ]
        ].to_string(index=False)
    )
    interval_rows = []
    scores = pd.read_csv(metrics / "conformal_summary.csv")
    for sc in ["A", "B"]:
        interval_id = summary["conformal_model_" + sc.lower()]
        r = scores.loc[
            (scores.scenario == sc)
            & (scores.method == "C2")
            & (scores.alpha == 0.10)
            & (scores.model_id == interval_id)
        ]
        assert len(r) == 1
        methods = {
            "repo_" + interval_id: r.iloc[0].to_dict(),
            "improved_ensemble": json.loads(
                (runs / "improved-01/final" / sc / "test_summary.json").read_text()
            ),
            "VietPrice-Stack": json.loads(
                (runs / "vietprice-stack" / sc / "interval.json").read_text()
            ),
            "VietPrice-Hybrid": json.loads(
                (runs / "vietprice-hybrid" / sc / "interval.json").read_text()
            ),
        }
        for label, method in methods.items():
            interval_rows.append(
                dict(
                    scenario=sc,
                    model=label,
                    **{
                        k: method[k]
                        for k in [
                            "coverage",
                            "mean_width_log",
                            "median_ratio_hi_lo",
                            "interval_score",
                        ]
                    },
                )
            )
    pd.DataFrame(interval_rows).to_csv(out / "interval_benchmark.csv", index=False)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "run_id": summary["run_id"],
                "prepare_id": summary["prepare_id"],
                "bundle_model": bundle["model_id"],
                "test_id_and_label_checks": "verified for all three improved systems in A and B",
            },
            indent=2,
        )
    )
    # Verify the app's actual saved model against pipeline predictions, starting from raw listings.
    import pyarrow.parquet as pq

    from app.inference import ValuationInferenceService

    deployed = bundle["model_id"]
    test = pd.read_parquet(
        root / "outputs/predictions" / f"A_{deployed}_test_C2.parquet"
    ).sample(12, random_state=114)
    payload = {}
    for shard, g in test.groupby(test.row_id.str[:2]):
        positions = {int(r.split("_")[1]): r for r in g.row_id}
        offset = 0
        for batch in pq.ParquetFile(
            runs / "improved-01/raw" / f"shard_{int(shard):04}.parquet"
        ).iter_batches(batch_size=4096):
            for i, rid in positions.items():
                if offset <= i < offset + len(batch):
                    payload[rid] = batch.slice(i - offset, 1).to_pylist()[0]
            offset += len(batch)
    svc = ValuationInferenceService.load(root / "models/bundle_a")
    result = [svc.predict_single(payload[r]) for r in test.row_id]
    values = pd.DataFrame(result)[["pred_price_vnd", "q_lo_vnd", "q_hi_vnd"]].to_numpy()
    max_error = float(
        np.abs(np.log(values) - test[["y_pred", "q_lo", "q_hi"]].to_numpy()).max()
    )
    assert max_error < 1e-6, max_error
    (out / "demo_replay.json").write_text(
        json.dumps(
            {"model": deployed, "rows": len(test), "max_error_log": max_error}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "comparison")
    main(parser.parse_args().output_dir)
