"""Predict the total asking price (VND) from a JSON listing using a saved A or B model."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.config import load_config
from src.data.location_normalizer import LocationNormalizer
from src.data.tabular_cleaner import clean_tabular_domain
from src.data.text_masker import mask_money_text
from src.data.text_normalizer import normalize_text

from ..paths import PRIOR as root
from .features import design, offset


class PriceModel:
    def __init__(self, scenario):
        models = root / "models" / scenario
        self.meta = json.loads(
            (root / "final" / scenario / "test_summary.json").read_text()
        )
        self.reference = joblib.load(models / "reference.joblib")
        self.cfg = load_config(root / "configs/run.yaml")
        self.normalizer = LocationNormalizer(root / "configs/location_aliases_v1.yaml")
        self.points = []
        self.bounds = []
        self.tab, self.text = joblib.load(models / "transformers.joblib")
        if self.meta["ridge_weight"]:
            self.ridge = joblib.load(models / "ridge_unit.joblib")
        if self.meta["tree_model"] != "M0":
            for seed in self.meta["seeds"]:
                self.points.append(
                    CatBoostRegressor().load_model(
                        str(models / f"{self.meta['tree_model']}_{seed}.cbm")
                    )
                )
            self.bounds = [
                CatBoostRegressor().load_model(str(models / f"quantile_{a}.cbm"))
                for a in [0.05, 0.95]
            ]

    def predict(self, listings):
        frame = pd.DataFrame(listings).copy()
        for key in ["name", "description"]:
            if key not in frame:
                frame[key] = ""
            frame[key] = frame[key].map(normalize_text)
        frame["text_masked"] = [
            f"{mask_money_text(n)}. {mask_money_text(d)}".strip(". ").strip()
            for n, d in zip(frame.name, frame.description)
        ]
        frame = clean_tabular_domain(
            self.normalizer.normalize_df(frame), self.cfg["cleaning"]
        )
        if (
            "area" not in frame
            or not frame.area.between(
                self.cfg["cleaning"]["min_area_m2"], self.cfg["cleaning"]["max_area_m2"]
            ).all()
        ):
            raise ValueError("Diện tích thiếu hoặc nằm ngoài miền huấn luyện.")
        q = self.meta["calibration_q"]
        w = self.meta["ridge_weight"]
        ridge = (
            self.ridge.predict(self.text.transform_sparse(frame.text_masked.tolist()))
            + np.log(frame.area.to_numpy())
            if w
            else 0
        )

        if self.points:
            x, _ = design(
                frame,
                self.tab,
                self.text.transform_svd(frame.text_masked.tolist()),
                self.meta["enriched"],
            )
            base = offset(frame, self.meta["target"], self.reference)

            def predict(m):
                return (1 - w) * (m.predict(x) + base) + w * ridge

            point = np.mean([predict(m) for m in self.points], axis=0)
            if self.meta["interval_method"] == "C2":
                lo, hi = map(predict, self.bounds)
                lo, hi = np.minimum(lo, hi) - q, np.maximum(lo, hi) + q
            else:
                lo, hi = point - q, point + q
        else:
            point = (1 - w) * self.reference.predict(frame) + w * ridge
            lo, hi = point - q, point + q
        return pd.DataFrame(
            {
                "pred_vnd": np.exp(point),
                "lower_vnd": np.exp(lo),
                "upper_vnd": np.exp(hi),
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["A", "B"])
    parser.add_argument("json_listing", type=Path)
    args = parser.parse_args()
    print(
        PriceModel(args.scenario)
        .predict([json.loads(args.json_listing.read_text())])
        .to_json(orient="records")
    )
