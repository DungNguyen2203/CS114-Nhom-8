"""Train on the existing splits, select one joint validation rule, then score frozen test sets."""

import argparse
import json
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import Ridge

from src.eval.conformal import finite_sample_quantile
from src.eval.metrics import compute_interval_metrics, compute_point_metrics
from src.features.tabular_features import CATEGORICAL_COLS, FLAG_COLS, NUMERIC_BASE_COLS

from ..paths import HYBRID as ROOT
from ..paths import PRIOR, STACK
from .hybrid import (
    NAMES,
    Hybrid,
    char_matrix,
    combined,
    fit_adjustments,
)


def load(scenario, splits):
    proc = PRIOR / "data/processed"
    man = pd.read_parquet(
        proc / "splits" / f"scenario_{scenario.lower()}_manifest.parquet"
    )
    man = man.loc[man.split.isin(splits)]
    cols = list(
        dict.fromkeys(
            [
                "row_id",
                "y_true",
                "month",
                "district_key",
                "name_masked",
                "description_masked",
                "text_masked",
                *NUMERIC_BASE_COLS,
                *CATEGORICAL_COLS,
                *FLAG_COLS,
            ]
        )
    )
    ids = set(man.row_id)
    parts = []
    for b in pq.ParquetFile(proc / "clean.parquet").iter_batches(
        columns=cols, batch_size=20000
    ):
        frame = b.to_pandas()
        parts.append(frame.loc[frame.row_id.isin(ids)])
    data = pd.concat(parts).set_index("row_id", drop=False)
    return {
        s: data.loc[g.row_id].reset_index(drop=True) for s, g in man.groupby("split")
    }


def fit(scenario):
    (ROOT / scenario).mkdir(parents=True, exist_ok=True)
    parts = load(scenario, ["train", "val"])
    tr, va = parts["train"], parts["val"]
    _, text = joblib.load(PRIOR / "models" / scenario / "transformers.joblib")
    print("Encoding masked text", len(tr), flush=True)
    word = text.transform_sparse(tr.text_masked.tolist())
    char = char_matrix(tr)
    idf = TfidfTransformer(sublinear_tf=False)
    x = combined(word, idf.fit_transform(char))
    del word, char
    unit = tr.y_true.to_numpy() - np.log(tr.area.to_numpy())

    def train(matrix, y, sample_weight=None):
        return Ridge(alpha=5, solver="lsqr", tol=0.0005, max_iter=200).fit(
            matrix, y, sample_weight=sample_weight
        )

    lin = train(x, unit)
    counts = tr.district_key.value_counts()
    sw = np.clip((tr.district_key.map(counts).to_numpy() / 300.0) ** (-0.25), 0.45, 3.0)
    balanced = train(x, unit, sw / sw.mean())
    folds = (
        pd.read_parquet(STACK / scenario / "oof.parquet")
        .set_index("row_id")
        .loc[tr.row_id, "fold"]
        .to_numpy()
    )
    residual = np.full(len(tr), np.nan)
    for k in range(5):
        hold = folds == k
        history = folds < k if scenario == "A" else folds != k
        assert not (history & hold).any()
        residual[hold] = unit[hold] - train(x[history], unit[history]).predict(x[hold])
        print("Residual fold", k, flush=True)
    valid = np.isfinite(residual)
    tables = fit_adjustments(tr.loc[valid], residual[valid])
    del x
    joblib.dump(
        (idf, lin, balanced, counts, tables),
        ROOT / scenario / "text.joblib",
        compress=1,
    )
    p = Hybrid(scenario).components(va)
    pd.DataFrame(p, columns=NAMES).assign(
        row_id=va.row_id, y_true=va.y_true
    ).to_parquet(ROOT / scenario / "validation.parquet", index=False)
    print("Validation ready", scenario, flush=True)


def choose():
    matrices = []
    base = []
    for scenario in ["A", "B"]:
        v = pd.read_parquet(ROOT / scenario / "validation.parquet")
        matrices.append(v[NAMES].to_numpy() - v.y_true.to_numpy()[:, None])
        base.append(
            json.loads((STACK / scenario / "selection.json").read_text())["val_mae_log"]
        )
    # Integer compositions in steps of 10%; maximize the worst relative validation gain versus VietPrice-Stack.
    rows = []
    for separators in combinations(range(10 + len(NAMES) - 1), len(NAMES) - 1):
        w = (np.diff([-1, *separators, 10 + len(NAMES) - 1]) - 1) / 10
        mae = [np.abs(m @ w).mean() for m in matrices]
        ratio = np.array(mae) / base
        rows.append(
            dict(
                **dict(zip(NAMES, w)),
                A=mae[0],
                B=mae[1],
                worst_ratio=ratio.max(),
                avg_ratio=ratio.mean(),
            )
        )
    table = pd.DataFrame(rows).sort_values(["worst_ratio", "avg_ratio"])
    table.to_csv(ROOT / "validation_grid.csv", index=False)
    best = table.iloc[0]
    meta = {
        "weights": best[NAMES].to_dict(),
        "val_mae": best[["A", "B"]].to_dict(),
        "support_formula": "n_train_district / (n_train_district + 30)",
    }
    (ROOT / "selection.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)


def evaluate(scenario):
    weights = json.loads((ROOT / "selection.json").read_text())["weights"]
    w = np.array([weights[k] for k in NAMES])
    frames = load(scenario, ["cal", "test"])
    model = Hybrid(scenario)
    for split in ["cal", "test"]:
        f = frames[split]
        components = model.components(f)
        pred = components @ w
        true = f.y_true.to_numpy()
        if split == "cal":
            q = finite_sample_quantile(np.abs(pred - true), 0.10)
            (ROOT / scenario / "calibration.json").write_text(
                json.dumps({"q": q, "method": "C1", "n": len(f)})
            )
        else:
            prior = (
                pd.read_parquet(PRIOR / "final" / scenario / "test_predictions.parquet")
                .set_index("row_id")
                .loc[f.row_id]
            )
            stack = (
                pd.read_parquet(STACK / scenario / "predictions.parquet")
                .set_index("row_id")
                .loc[f.row_id]
            )
            np.testing.assert_array_equal(true, prior.y_true)
            np.testing.assert_array_equal(true, stack.y_true)
            models = {
                "M4": prior.baseline_M4.to_numpy(),
                "previous": prior.y_pred.to_numpy(),
                "VietPrice-Stack": stack["VietPrice-Stack"].to_numpy(),
                "VietPrice-Hybrid": pred,
            }
            rows = [
                dict(scenario=scenario, model=k, **compute_point_metrics(true, v))
                for k, v in models.items()
            ]
            pd.DataFrame(rows).to_csv(ROOT / scenario / "metrics.csv", index=False)
            (ROOT / scenario / "interval.json").write_text(
                json.dumps(compute_interval_metrics(true, pred - q, pred + q), indent=2)
            )
            saved = (
                f[["row_id", "district_key", "y_true"]]
                .copy()
                .assign(**models, q_lo=pred - q, q_hi=pred + q)
            )
            saved.to_parquet(ROOT / scenario / "predictions.parquet", index=False)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "select", "eval"])
    parser.add_argument("scenario", nargs="?", choices=["A", "B"])
    args = parser.parse_args()
    if args.stage == "select":
        choose()
    elif args.stage == "fit":
        fit(args.scenario)
    else:
        evaluate(args.scenario)
