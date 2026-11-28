"""Choose a frozen ensemble weight on validation; use calibration to fit the conformal threshold."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRegressor

from src.eval.conformal import fit_apply_conformal
from src.eval.metrics import compute_interval_metrics, compute_point_metrics
from src.features.tabular_features import CATEGORICAL_COLS, FLAG_COLS, NUMERIC_BASE_COLS

from ..paths import PRIOR as root
from .features import design, offset


def run(scenario):
    stage = root / "outputs" / scenario
    final = root / "final" / scenario
    final.mkdir(parents=True, exist_ok=True)
    models = root / "models" / scenario
    info = json.loads((stage / "selection.json").read_text())
    tab, text = joblib.load(models / "transformers.joblib")
    ridge = joblib.load(models / "ridge_unit.joblib")
    ref = joblib.load(models / "reference.joblib")
    name = info["tree_model"]
    trees = (
        [
            CatBoostRegressor().load_model(str(models / f"{name}_{s}.cbm"))
            for s in info["seeds"]
        ]
        if name != "M0"
        else []
    )
    qs = (
        [
            CatBoostRegressor().load_model(str(models / f"quantile_{a}.cbm"))
            for a in [0.05, 0.95]
        ]
        if trees
        else []
    )
    baseline = CatBoostRegressor().load_model(str(models / "M4_total_42.cbm"))
    proc = root / "data/processed"
    man = pd.read_parquet(
        proc / "splits" / f"scenario_{scenario.lower()}_manifest.parquet"
    )
    ids = set(man.loc[man.split != "train", "row_id"])
    cols = list(
        dict.fromkeys(
            [
                "row_id",
                "price",
                "y_true",
                "district_key",
                "month",
                "text_masked",
                *CATEGORICAL_COLS,
                *NUMERIC_BASE_COLS,
                *FLAG_COLS,
            ]
        )
    )
    frames = []
    for batch in pq.ParquetFile(proc / "clean.parquet").iter_batches(
        batch_size=25000, columns=cols
    ):
        frame = batch.to_pandas()
        frames.append(frame.loc[frame.row_id.isin(ids)])
    data = pd.concat(frames).set_index("row_id", drop=False)
    reports = {}
    for split in ["val", "cal", "test"]:
        f = data.loc[man.loc[man.split == split, "row_id"]].reset_index(drop=True)
        sparse = text.transform_sparse(f.text_masked.tolist())
        svd = text.svd.transform(sparse)
        linear = ridge.predict(sparse) + np.log(f.area.to_numpy())
        x, _ = design(f, tab, svd, info["enriched"])
        base = offset(f, info["target"], ref) if trees else ref.predict(f)
        each = [m.predict(x) + base for m in trees] if trees else [base]
        nonlinear = np.mean(each, axis=0)
        if split == "val":
            ranking = []
            for w in [0.0, 0.25, 0.50, 0.75, 1.0]:
                ranking.append(
                    dict(
                        ridge_weight=w,
                        **compute_point_metrics(
                            f.y_true, (1 - w) * nonlinear + w * linear
                        ),
                    )
                )
            pd.DataFrame(ranking).to_csv(final / "weights_validation.csv", index=False)
            best = min(ranking, key=lambda r: r["MAE_log"])
            w = best["ridge_weight"]
            info.update(
                ridge_weight=w,
                winner=f"{name}+{w:g}*ridge (convex blend)",
                validation_MAE_log=best["MAE_log"],
                interval_method="C2" if qs and w < 1 else "C1",
            )
            (final / "selection.json").write_text(json.dumps(info, indent=2))
            print(
                "Validation selection:", scenario, name, w, best["MAE_log"], flush=True
            )
            continue
        p = (
            f[
                [
                    "row_id",
                    "y_true",
                    "property_type_name",
                    "province_norm",
                    "district_key",
                    "month",
                ]
            ]
            .copy()
            .assign(split=split, scenario=scenario, model_id=info["winner"])
        )
        p["y_pred"] = (1 - w) * nonlinear + w * linear
        for s, yp in zip(info["seeds"], each):
            p[f"pred_seed_{s}"] = (1 - w) * yp + w * linear
        if info["interval_method"] == "C2":
            for key, m in zip(["q_lo", "q_hi"], qs):
                p[key] = (1 - w) * (m.predict(x) + base) + w * linear
        if split == "test":
            x0, _ = design(f, tab, svd, False) if info["enriched"] else (x, None)
            p["baseline_M4"] = baseline.predict(x0)
            p["baseline_M0"] = ref.predict(f)
        reports[split] = p
    cal = reports["cal"]
    test = fit_apply_conformal(
        cal, reports["test"], method=info["interval_method"], alpha=0.10
    )
    test.to_parquet(final / "test_predictions.parquet", index=False)
    cal.to_parquet(final / "cal_predictions.parquet", index=False)
    metrics = compute_point_metrics(test.y_true, test.y_pred)
    summary = dict(
        **info,
        counts={k: int(v) for k, v in man.split.value_counts().items()},
        calibration_q=float(test.conformal_q.iloc[0]),
        **metrics,
        **compute_interval_metrics(
            test.y_true, test.q_lo, test.q_hi, crossed_raw=test.get("crossed_raw")
        ),
    )
    (final / "test_summary.json").write_text(json.dumps(summary, indent=2))
    per_seed = [
        dict(seed=s, **compute_point_metrics(test.y_true, test[f"pred_seed_{s}"]))
        for s in info["seeds"]
    ]
    pd.DataFrame(per_seed).to_csv(final / "test_seeds.csv", index=False)
    rows = []
    for dim in ["province_norm", "property_type_name", "month"]:
        for label, g in test.groupby(dim):
            rows.append(
                dict(
                    dimension=dim,
                    group=label,
                    **compute_point_metrics(g.y_true, g.y_pred),
                    **compute_interval_metrics(g.y_true, g.q_lo, g.q_hi),
                )
            )
    pd.DataFrame(rows).to_csv(final / "subgroups.csv", index=False)
    rows = []
    for base_name in ["baseline_M4", "baseline_M0"]:
        rows.append(
            dict(model=base_name, **compute_point_metrics(test.y_true, test[base_name]))
        )
    pd.DataFrame(rows).to_csv(final / "baselines.csv", index=False)
    print("Finished", scenario, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["A", "B"])
    run(parser.parse_args().scenario)
