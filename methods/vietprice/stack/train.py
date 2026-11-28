import argparse
import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRegressor
from scipy.sparse import vstack
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from src.eval.conformal import finite_sample_quantile
from src.eval.metrics import compute_interval_metrics, compute_point_metrics
from src.features.tabular_features import CATEGORICAL_COLS, FLAG_COLS, NUMERIC_BASE_COLS

from ..paths import PRIOR
from ..paths import STACK as ROOT
from .model import Experts, meta_inputs, sparse_features


def save(file, obj):
    file.write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def groups_for(train, scenario):
    if scenario == "B":
        yield from GroupKFold(n_splits=5).split(train, groups=train.district_key)
    else:
        days = train.published_at.astype(str).str[:10].to_numpy()
        for block in np.array_split(np.unique(days), 6)[1:]:
            yield np.flatnonzero(days < block[0]), np.flatnonzero(np.isin(days, block))


def hashed(frame):
    return vstack(
        [sparse_features(frame.iloc[i : i + 8000]) for i in range(0, len(frame), 8000)],
        format="csr",
    )


def linear_model():
    return Ridge(alpha=5.0, solver="lsqr", tol=0.0005, max_iter=180)


def run(scenario):
    out = ROOT / scenario
    out.mkdir(parents=True, exist_ok=True)
    proc = PRIOR / "data/processed"
    manifest = pd.read_parquet(
        proc / "splits" / f"scenario_{scenario.lower()}_manifest.parquet"
    )
    ids = set(manifest.row_id)
    cols = list(
        dict.fromkeys(
            [
                "row_id",
                "y_true",
                "name_masked",
                "text_masked",
                "district_key",
                "published_at",
                *NUMERIC_BASE_COLS,
                *CATEGORICAL_COLS,
                *FLAG_COLS,
            ]
        )
    )
    batches = []
    for batch in pq.ParquetFile(proc / "clean.parquet").iter_batches(
        batch_size=20000, columns=cols
    ):
        f = batch.to_pandas()
        batches.append(f[f.row_id.isin(ids)])
    data = pd.concat(batches).set_index("row_id", drop=False)
    parts = {
        s: data.loc[g.row_id].reset_index(drop=True)
        for s, g in manifest.groupby("split")
    }
    del data, batches
    tr, va = parts["train"], parts["val"]
    print("Creating hashed features", len(tr), flush=True)
    xt = hashed(tr)
    y = tr.y_true.to_numpy() - np.log(tr.area.to_numpy())
    oof = np.full(len(tr), np.nan)
    fold_ids = np.full(len(tr), -1)
    audit = []
    for fold, (fit, hold) in enumerate(groups_for(tr, scenario)):
        if scenario == "A":
            assert (
                tr.published_at.iloc[fit].astype(str).str[:10].max()
                < tr.published_at.iloc[hold].astype(str).str[:10].min()
            )
        else:
            assert set(tr.district_key.iloc[fit]).isdisjoint(tr.district_key.iloc[hold])
        assert np.intersect1d(fit, hold).size == 0 and (fold_ids[hold] == -1).all()
        oof[hold] = linear_model().fit(xt[fit], y[fit]).predict(xt[hold])
        fold_ids[hold] = fold
        audit.append({"fold": fold, "n_fit": len(fit), "n_hold": len(hold)})
        print("OOF fold", fold, len(hold), flush=True)
    save(out / "folds.json", audit)
    pd.DataFrame(
        {"row_id": tr.row_id, "fold": fold_ids, "oof_log_unit": oof}
    ).to_parquet(out / "oof.parquet", index=False)
    ridge = linear_model().fit(xt, y)
    del xt
    joblib.dump(ridge, out / "ridge.joblib")
    xv_hash = hashed(va)
    v_score = ridge.predict(xv_hash)
    del xv_hash
    experts = Experts(scenario)
    mask = np.isfinite(oof)
    train = tr.loc[mask].reset_index(drop=True)
    x, cats, _ = experts.tree_inputs(train)
    mx = meta_inputs(x, oof[mask], train)
    del x, _
    xv, _, text = experts.tree_inputs(va)
    vm = meta_inputs(xv, v_score, va)
    val_ridge = v_score + np.log(va.area.to_numpy())
    incumbent, _, _ = experts.incumbent(va, xv, text)
    validation = {"incumbent": incumbent, "ridge": val_ridge}
    trees = {}
    for loss, depth, seed in [("RMSE", 7, 42), ("MAE", 6, 17)]:
        m = CatBoostRegressor(
            loss_function=loss,
            eval_metric="MAE",
            iterations=1500,
            depth=depth,
            learning_rate=0.075,
            thread_count=8,
            max_ctr_complexity=1,
            random_seed=seed,
            allow_writing_files=False,
            verbose=False,
        )
        m.fit(
            mx,
            y[mask] - oof[mask],
            cat_features=cats,
            eval_set=(vm, va.y_true - val_ridge),
            early_stopping_rounds=120,
        )
        m.save_model(str(out / (loss + ".cbm")))
        validation[loss] = val_ridge + m.predict(vm, thread_count=4)
        trees[loss] = m
        print(
            loss,
            m.tree_count_,
            compute_point_metrics(va.y_true, validation[loss])["MAE_log"],
            flush=True,
        )
    del mx, vm
    names = list(validation)
    vmat = np.array(list(validation.values()))
    # Fixed simplex grid, including each standalone expert and the frozen incumbent.
    weights = [
        np.array([a, b, c, 10 - a - b - c]) / 10
        for a, b, c in product(range(11), repeat=3)
        if a + b + c <= 10
    ]
    records = [
        dict(
            **dict(zip(names, w.tolist())),
            mae_log=float(np.abs(w @ vmat - va.y_true.to_numpy()).mean()),
        )
        for w in weights
    ]
    pd.DataFrame(records).to_csv(out / "validation_grid.csv", index=False)
    best = min(records, key=lambda r: r["mae_log"])
    w = np.array([best[n] for n in names])
    save(
        out / "selection.json",
        {
            "scenario": scenario,
            "weights": dict(zip(names, w.tolist())),
            "val_mae_log": best["mae_log"],
            "incumbent_val_mae_log": float(np.abs(incumbent - va.y_true).mean()),
            "meta_train": len(train),
        },
    )
    print("Selection frozen", best, flush=True)
    for split in ["cal", "test"]:
        frame = parts[split]
        r = ridge.predict(hashed(frame))
        linear = r + np.log(frame.area.to_numpy())
        x, _, text = experts.tree_inputs(frame)
        prev, lo, hi = experts.incumbent(frame, x, text)
        mx = meta_inputs(x, r, frame)
        components = {
            "incumbent": prev,
            "ridge": linear,
            **{k: linear + m.predict(mx, thread_count=4) for k, m in trees.items()},
        }
        pred = w @ np.array(list(components.values()))
        lo, hi = lo + pred - prev, hi + pred - prev
        actual = frame.y_true.to_numpy()
        if split == "cal":
            q = finite_sample_quantile(
                np.maximum.reduce([np.zeros(len(frame)), lo - actual, actual - hi]), 0.1
            )
            save(out / "calibration.json", {"q": q, "n": len(frame), "alpha": 0.1})
        else:
            prior = (
                pd.read_parquet(PRIOR / "final" / scenario / "test_predictions.parquet")
                .set_index("row_id")
                .loc[frame.row_id]
            )
            np.testing.assert_allclose(prev, prior.y_pred, atol=1e-8, rtol=0)
            components["M4"] = prior.baseline_M4.to_numpy()
            components["VietPrice-Stack"] = pred
            metrics = [
                dict(model=k, **compute_point_metrics(actual, v))
                for k, v in components.items()
            ]
            pd.DataFrame(metrics).to_csv(out / "test_metrics.csv", index=False)
            save(
                out / "interval.json", compute_interval_metrics(actual, lo - q, hi + q)
            )
            df = (
                frame[["row_id", "district_key", "y_true"]]
                .copy()
                .assign(**components, q_lo=lo - q, q_hi=hi + q)
            )
            df.to_parquet(out / "predictions.parquet", index=False)
            print("Test", metrics[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["A", "B"])
    run(parser.parse_args().scenario)
