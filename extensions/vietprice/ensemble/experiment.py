"""Select only on validation, calibrate, then report held-out predictions for A or B."""

import argparse
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src.eval.conformal import fit_apply_conformal
from src.eval.leakage_checks import verify_split_leakage
from src.eval.metrics import compute_interval_metrics, compute_point_metrics
from src.features.tabular_features import (
    CATEGORICAL_COLS,
    FLAG_COLS,
    NUMERIC_BASE_COLS,
    TabularFeatureExtractor,
)
from src.features.tfidf_features import TfidfSvdExtractor
from src.models.m0_median import M0GroupMedianModel

from ..paths import PRIOR as root
from .features import design, offset


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def cross_reference(train, scenario):
    oof = np.empty(len(train))
    if scenario == "A":
        months = train.month.to_numpy()
        for month in np.unique(months):
            idx = months == month
            history = train.loc[months < month]
            oof[idx] = (
                M0GroupMedianModel().fit(history).predict(train.loc[idx])
                if len(history)
                else np.log(train.area[idx] * 50e6)
            )
    else:
        for fit, hold in GroupKFold(n_splits=5).split(train, groups=train.district_key):
            oof[hold] = (
                M0GroupMedianModel().fit(train.iloc[fit]).predict(train.iloc[hold])
            )
    return oof


def run(scenario):
    proc = root / "data/processed"
    out = root / "outputs" / scenario
    models = root / "models" / scenario
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    man = pd.read_parquet(
        proc / "splits" / f"scenario_{scenario.lower()}_manifest.parquet"
    )
    cols = list(
        dict.fromkeys(
            [
                "row_id",
                "y_true",
                "price",
                "month",
                "district_key",
                "text_masked",
                *NUMERIC_BASE_COLS,
                *FLAG_COLS,
                *CATEGORICAL_COLS,
            ]
        )
    )
    ids = set(man.row_id)
    batches = []
    for batch in pq.ParquetFile(proc / "clean.parquet").iter_batches(
        batch_size=12000, columns=cols
    ):
        f = batch.to_pandas()
        batches.append(f[f.row_id.isin(ids)])
    df = pd.concat(batches, ignore_index=True).set_index("row_id", drop=False)
    del batches
    save(out / "leakage.json", verify_split_leakage(man, df, scenario=scenario))
    parts = {
        s: df.loc[g.row_id].reset_index(drop=True) for s, g in man.groupby("split")
    }
    del df
    tr, va = parts["train"], parts["val"]
    y = tr.y_true.to_numpy()
    ref = M0GroupMedianModel().fit(tr)
    joblib.dump(ref, models / "reference.joblib")
    tab = TabularFeatureExtractor().fit(tr)
    text = TfidfSvdExtractor(svd_components=64)
    print(scenario, "fitting train-only TF-IDF/SVD", len(tr), flush=True)
    _, train_svd = text.fit_transform(tr.text_masked.tolist())
    ridge = Ridge(alpha=10, solver="lsqr", tol=1e-4)
    ridge.fit(_, y - np.log(tr.area))
    del _
    ridge_val = ridge.predict(text.transform_sparse(va.text_masked.tolist())) + np.log(
        va.area.to_numpy()
    )
    joblib.dump(ridge, models / "ridge_unit.joblib")
    joblib.dump((tab, text), models / "transformers.joblib", compress=1)
    svd = {"train": train_svd, "val": text.transform_svd(va.text_masked.tolist())}
    specs = {
        "M0": ("median", False),
        "M4_total": ("total", False),
        "M4_unit": ("unit", False),
        "M4_unit_plus": ("unit", True),
        "M4_reference_plus": ("reference", True),
    }
    train_ref = cross_reference(tr, scenario)
    matrices = {}
    val_records = []
    blends = {name: 0.0 for name in specs}

    def add(name, pred, n_trees, elapsed):
        val_records.append(
            dict(
                model=name,
                trees=n_trees,
                seconds=elapsed,
                **compute_point_metrics(va.y_true, pred),
            )
        )
        pd.DataFrame(val_records).to_csv(out / "validation.csv", index=False)
        print(scenario, name, val_records[-1]["MAE_log"], n_trees, flush=True)

    add("M0", ref.predict(va), 0, 0)
    params = {
        "iterations": 1200,
        "depth": 6,
        "learning_rate": 0.09,
        "thread_count": 8,
        "max_ctr_complexity": 1,
        "allow_writing_files": False,
        "verbose": False,
    }

    def fit(name, seed, loss="RMSE", iterations=None):
        target, extra = specs[name]
        if extra not in matrices:
            xt, cats = design(tr, tab, svd["train"], extra)
            xv, _ = design(va, tab, svd["val"], extra)
            matrices[extra] = (xt, xv, cats)
        xt, xv, cats = matrices[extra]
        ot = train_ref if target == "reference" else offset(tr, target, ref)
        ov = offset(va, target, ref)
        kw = dict(params, random_seed=seed, loss_function=loss)
        if iterations:
            kw["iterations"] = iterations
        m = CatBoostRegressor(**kw, eval_metric="MAE" if loss == "RMSE" else loss)
        m.fit(
            xt,
            y - ot,
            cat_features=cats,
            eval_set=(xv, va.y_true.to_numpy() - ov),
            early_stopping_rounds=100,
        )
        return m, m.predict(xv) + ov

    for name in list(specs)[1:]:
        start = time.monotonic()
        m, pred = fit(name, 42)
        m.save_model(str(models / f"{name}_42.cbm"))
        add(name, pred, m.tree_count_, time.monotonic() - start)
        mixed = name + "_ridge25"
        blends[mixed] = 0.25
        add(
            mixed,
            0.75 * pred + 0.25 * ridge_val,
            m.tree_count_,
            time.monotonic() - start,
        )
    selected = min(val_records, key=lambda r: r["MAE_log"])["model"]
    winner = selected.removesuffix("_ridge25")
    blend = blends[selected]
    target, extra = specs[winner]
    seeds = [42] if winner == "M0" else [42, 17, 2026]
    point_models = []
    if winner != "M0":
        for seed in seeds:
            if seed == 42:
                m = CatBoostRegressor().load_model(str(models / f"{winner}_42.cbm"))
            else:
                m, _ = fit(winner, seed)
                m.save_model(str(models / f"{winner}_{seed}.cbm"))
            point_models.append(m)
    choice = {
        "scenario": scenario,
        "winner": selected,
        "tree_model": winner,
        "ridge_weight": blend,
        "target": target,
        "enriched": extra,
        "seeds": seeds,
        "point_aggregation": "mean of log predictions",
        "params": params,
        "alpha": 0.1,
    }
    save(out / "selection.json", choice)
    qs = []
    if point_models:
        for a in [0.05, 0.95]:
            m, _ = fit(winner, 42, loss=f"Quantile:alpha={a}")
            m.save_model(str(models / f"quantile_{a}.cbm"))
            qs.append(m)
    matrices.clear()
    gc.collect()
    scored = {}
    for split in ["cal", "test"]:
        frame = parts[split]
        scored[split] = (
            frame[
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
            .assign(split=split, scenario=scenario, model_id=selected)
        )
        if point_models:
            x, _ = design(
                frame, tab, text.transform_svd(frame.text_masked.tolist()), extra
            )
            base = offset(frame, target, ref)
            ridge_prediction = (
                (
                    ridge.predict(text.transform_sparse(frame.text_masked.tolist()))
                    + np.log(frame.area.to_numpy())
                )
                if blend
                else 0
            )
            predictions = []
            for seed, m in zip(seeds, point_models):
                p = (1 - blend) * (m.predict(x) + base) + blend * ridge_prediction
                scored[split][f"pred_seed_{seed}"] = p
                predictions.append(p)
            scored[split]["y_pred"] = np.mean(predictions, axis=0)
            scored[split]["q_lo"] = (1 - blend) * (
                qs[0].predict(x) + base
            ) + blend * ridge_prediction
            scored[split]["q_hi"] = (1 - blend) * (
                qs[1].predict(x) + base
            ) + blend * ridge_prediction
        else:
            scored[split]["y_pred"] = ref.predict(frame)
    c = fit_apply_conformal(
        scored["cal"], scored["test"], method="C2" if qs else "C1", alpha=0.1
    )
    c.to_parquet(out / "test_predictions.parquet", index=False)
    scored["cal"].to_parquet(out / "cal_predictions.parquet", index=False)
    start = time.perf_counter()
    sample = parts["test"].iloc[:1]
    for _ in range(30):
        if point_models:
            x, _ = design(
                sample, tab, text.transform_svd(sample.text_masked.tolist()), extra
            )
            base = offset(sample, target, ref)
            rp = (
                ridge.predict(text.transform_sparse(sample.text_masked.tolist()))
                + np.log(sample.area.to_numpy())
                if blend
                else 0.0
            )
            _predictions = [
                (1 - blend) * (m.predict(x, thread_count=1) + base) + blend * rp
                for m in point_models + qs
            ]
        else:
            ref.predict(sample)
    summary = dict(
        **choice,
        counts={s: len(f) for s, f in parts.items()},
        calibration_q=float(c.conformal_q.iloc[0]),
        latency_ms=(time.perf_counter() - start) * 1000 / 30,
        **compute_point_metrics(c.y_true, c.y_pred),
        **compute_interval_metrics(
            c.y_true, c.q_lo, c.q_hi, crossed_raw=c.get("crossed_raw")
        ),
    )
    save(out / "test_summary.json", summary)
    te = parts["test"]
    base_x, _ = design(te, tab, text.transform_svd(te.text_masked.tolist()), False)
    base_tree = CatBoostRegressor().load_model(str(models / "M4_total_42.cbm"))
    base_predictions = {"M0": ref.predict(te), "M4_total": base_tree.predict(base_x)}
    pd.DataFrame(
        [
            dict(model=k, **compute_point_metrics(c.y_true, v))
            for k, v in base_predictions.items()
        ]
    ).to_csv(out / "test_baselines.csv", index=False)
    error_difference = np.abs(c.y_pred - c.y_true) - np.abs(
        base_predictions["M4_total"] - c.y_true
    )
    district_errors = (
        pd.DataFrame({"district": c.district_key, "delta": error_difference})
        .groupby("district")
        .delta.agg(["sum", "count"])
    )
    rng = np.random.default_rng(42)
    bootstrap = []
    for _ in range(1000):
        draw = rng.integers(0, len(district_errors), size=len(district_errors))
        bootstrap.append(
            district_errors["sum"].to_numpy()[draw].sum()
            / district_errors["count"].to_numpy()[draw].sum()
        )
    save(
        out / "comparison.json",
        {
            "baseline": "M4_total_seed42",
            "delta_mae_log": float(error_difference.mean()),
            "n_districts": len(district_errors),
            "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        },
    )
    results = []
    for key in ["property_type_name", "province_norm", "month"]:
        for group, g in c.groupby(key):
            results.append(
                dict(
                    dimension=key,
                    group=group,
                    **compute_point_metrics(g.y_true, g.y_pred),
                    **compute_interval_metrics(g.y_true, g.q_lo, g.q_hi),
                )
            )
    pd.DataFrame(results).to_csv(out / "subgroups.csv", index=False)
    if point_models:
        pd.DataFrame(
            [
                dict(seed=s, **compute_point_metrics(c.y_true, c[f"pred_seed_{s}"]))
                for s in seeds
            ]
        ).to_csv(out / "test_seeds.csv", index=False)
    print("DONE", scenario, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["A", "B"])
    run(parser.parse_args().scenario)
