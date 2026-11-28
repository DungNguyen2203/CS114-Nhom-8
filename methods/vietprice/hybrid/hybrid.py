"""VietPrice-Hybrid. Weights and district support rule are shared across scenarios."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import HashingVectorizer

from src.data.tabular_cleaner import clean_tabular_domain
from src.data.text_masker import mask_money_text
from src.data.text_normalizer import normalize_text

from ..paths import HYBRID as ROOT
from ..paths import PRIOR, STACK
from ..stack.model import Experts, meta_inputs, sparse_features

NAMES = [
    "local",
    "text",
    "balanced_text",
    "word_ridge",
    "supported_local",
    "adjusted_text",
]
KEYS = [
    ["district_key", "property_type_name"],
    ["district_key", "ward_norm", "property_type_name"],
    ["district_key", "street_norm", "property_type_name"],
    ["district_key", "project_norm", "property_type_name"],
]


def char_matrix(frame):
    encoder = HashingVectorizer(
        n_features=2**18,
        analyzer="char_wb",
        ngram_range=(3, 5),
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )
    blocks = []
    for start in range(0, len(frame), 2000):
        chunk = frame.iloc[start : start + 2000]
        blocks.append(
            encoder.transform(
                chunk.name_masked.fillna("")
                + " "
                + chunk.description_masked.fillna("").str.slice(0, 160)
            )
        )
    return vstack(blocks, format="csr")


def combined(word, char):
    return hstack([word, char * 0.75], format="csr")


def fit_adjustments(frame, residual):
    frame = frame.assign(residual=residual)
    result = []
    for keys in KEYS:
        valid = frame[keys].notna().all(axis=1) & ~frame[keys].isin(
            ["__MISSING__", ""]
        ).any(axis=1)
        grouped = (
            frame.loc[valid]
            .groupby(keys, observed=True)
            .residual.agg(["median", "size"])
        )
        result.append(grouped)
    return result


def adjustment(frame, tables):
    signal = np.zeros(len(frame))
    for keys, table in zip(KEYS, tables):
        g = table.reindex(pd.MultiIndex.from_frame(frame[keys]))
        n = g["size"].fillna(0).to_numpy()
        weight = n / (n + 15.0)
        signal = signal * (1 - weight) + weight * g["median"].fillna(0).to_numpy()
    return signal


class Hybrid:
    def __init__(self, scenario):
        self.scenario = scenario
        path = ROOT / scenario
        self.experts = Experts(scenario)
        self.idf, self.linear, self.balanced, self.districts, self.tables = joblib.load(
            path / "text.joblib"
        )
        self.word = joblib.load(PRIOR / "models" / scenario / "ridge_unit.joblib")
        self.local_linear = joblib.load(STACK / scenario / "ridge.joblib")
        self.local_trees = [
            CatBoostRegressor().load_model(str(STACK / scenario / (loss + ".cbm")))
            for loss in ("MAE", "RMSE")
        ]

    def components(self, frame):
        x, _, word = self.experts.tree_inputs(frame)
        features = combined(word, self.idf.transform(char_matrix(frame)))
        area = np.log(frame.area.to_numpy())
        text = self.linear.predict(features) + area
        balanced = self.balanced.predict(features) + area
        word_prediction = self.word.predict(word) + area
        loc = self.local_linear.predict(sparse_features(frame))
        mx = meta_inputs(x, loc, frame)
        local = (
            area
            + loc
            + np.mean([m.predict(mx, thread_count=4) for m in self.local_trees], axis=0)
        )
        count = frame.district_key.map(self.districts).fillna(0).to_numpy()
        support = count / (count + 30)
        adjusted = text + adjustment(frame, self.tables)
        experts = np.column_stack(
            [
                local,
                text,
                balanced,
                word_prediction,
                support * local + (1 - support) * text,
                adjusted,
            ]
        )
        return experts

    def predict(self, listings):
        frame = pd.DataFrame(listings).copy()
        for k in ["name", "description"]:
            if k not in frame:
                frame[k] = ""
            frame[k] = frame[k].map(normalize_text)
            frame[k + "_masked"] = frame[k].map(mask_money_text)
        frame["text_masked"] = [
            f"{a}. {b}".strip(". ").strip()
            for a, b in zip(frame.name_masked, frame.description_masked)
        ]
        old = self.experts.old
        frame = clean_tabular_domain(
            old.normalizer.normalize_df(frame), old.cfg["cleaning"]
        )
        if "area" not in frame or not frame.area.between(5, 50000).all():
            raise ValueError("Diện tích phải nằm trong miền 5–50.000 m².")
        weights = json.loads((ROOT / "selection.json").read_text())["weights"]
        point = self.components(frame) @ np.array([weights[n] for n in NAMES])
        q = json.loads((ROOT / self.scenario / "calibration.json").read_text())["q"]
        return pd.DataFrame(
            np.exp(np.column_stack([point, point - q, point + q])),
            columns=["price_vnd", "lower_vnd", "upper_vnd"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["A", "B"])
    parser.add_argument("listing", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.listing.read_text())
    print(
        Hybrid(args.scenario)
        .predict(rows if isinstance(rows, list) else [rows])
        .to_json(orient="records")
    )
