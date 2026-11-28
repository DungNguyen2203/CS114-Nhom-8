"""VietPrice-Stack features, frozen benchmark experts and deployment loader."""

import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.sparse import hstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import HashingVectorizer

from src.data.tabular_cleaner import clean_tabular_domain
from src.data.text_masker import mask_money_text
from src.data.text_normalizer import normalize_text

from ..ensemble.features import design, offset
from ..ensemble.predict import PriceModel
from ..paths import STACK as ROOT


def structured_tokens(frame):
    cols = [
        "property_type_name",
        "province_norm",
        "district_norm",
        "ward_norm",
        "street_norm",
        "project_norm",
    ]
    area_band = np.floor(np.log2(frame.area.to_numpy()) * 4).astype(int)
    for values, band in zip(
        frame[cols]
        .fillna("__MISSING__")
        .astype(str)
        .itertuples(index=False, name=None),
        area_band,
    ):
        kind, province, district, ward, street, project = values
        keys = [
            kind,
            province,
            (province, kind),
            (province, district),
            (province, district, kind),
            (province, district, ward, kind),
            (province, district, street, kind),
            (province, street, kind),
            (province, project, kind),
            (kind, band),
            (province, kind, band),
        ]
        yield [str(i) + "=" + str(key) for i, key in enumerate(keys)]


def sparse_features(frame):
    word = HashingVectorizer(
        n_features=2**19,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )
    title = HashingVectorizer(
        n_features=2**17, analyzer="char_wb", ngram_range=(3, 4), dtype=np.float32
    )
    geo = FeatureHasher(n_features=2**18, input_type="string", dtype=np.float32)
    return hstack(
        [
            word.transform(frame.text_masked),
            title.transform(frame.name_masked.fillna("")) * 0.65,
            geo.transform(structured_tokens(frame)) * 0.5,
        ],
        format="csr",
    )


class Experts:
    def __init__(self, scenario):
        self.old = PriceModel(scenario)

    def tree_inputs(self, frame):
        text_vectors = self.old.text.transform_sparse(frame.text_masked.tolist())
        svd = self.old.text.svd.transform(text_vectors)
        x, cats = design(frame, self.old.tab, svd, True)
        return x, cats, text_vectors

    def incumbent(self, frame, x, text_vectors):
        old = self.old
        base = offset(frame, old.meta["target"], old.reference)
        w = old.meta["ridge_weight"]
        linear = (
            old.ridge.predict(text_vectors) + np.log(frame.area.to_numpy())
            if w
            else 0.0
        )

        if not old.points:
            point = (1 - w) * base + w * linear
            return point, point, point

        def pred(model):
            return (1 - w) * (model.predict(x, thread_count=4) + base) + w * linear

        point = np.mean([pred(m) for m in old.points], axis=0)
        lo, hi = [pred(m) for m in old.bounds]
        return point, np.minimum(lo, hi), np.maximum(lo, hi)


def meta_inputs(x, unit_score, frame):
    matrix = x.copy()
    matrix["ridge_log_unit"] = unit_score
    matrix["estimated_total_floor_area"] = frame.area.to_numpy() * matrix.floor_count
    matrix["frontage_depth_to_area"] = (
        matrix.frontage_width * matrix.house_depth / frame.area.to_numpy()
    )
    return matrix


class VietPriceStack:
    def __init__(self, scenario):
        path = ROOT / scenario
        self.meta = json.loads((path / "selection.json").read_text())
        self.q = json.loads((path / "calibration.json").read_text())["q"]
        self.experts = Experts(scenario)
        self.ridge = joblib.load(path / "ridge.joblib")
        self.trees = {
            name: CatBoostRegressor().load_model(str(path / (name + ".cbm")))
            for name in ["RMSE", "MAE"]
            if self.meta["weights"][name] > 0
        }

    def predict_clean(self, frame):
        x, _, text = self.experts.tree_inputs(frame)
        incumbent, lo, hi = self.experts.incumbent(frame, x, text)
        score = self.ridge.predict(sparse_features(frame))
        ridge_total = score + np.log(frame.area.to_numpy())
        weights = self.meta["weights"]
        point = weights["incumbent"] * incumbent + weights["ridge"] * ridge_total
        mx = meta_inputs(x, score, frame)
        for name, m in self.trees.items():
            point += weights[name] * (ridge_total + m.predict(mx, thread_count=4))
        return np.column_stack(
            [point, lo + point - incumbent - self.q, hi + point - incumbent + self.q]
        )

    def predict(self, listings):
        frame = pd.DataFrame(listings).copy()
        for key in ["name", "description"]:
            if key not in frame:
                frame[key] = ""
            frame[key] = frame[key].map(normalize_text)
            frame[key + "_masked"] = frame[key].map(mask_money_text)
        frame["text_masked"] = [
            f"{a}. {b}".strip(". ").strip()
            for a, b in zip(frame.name_masked, frame.description_masked)
        ]
        old = self.experts.old
        frame = clean_tabular_domain(
            old.normalizer.normalize_df(frame), old.cfg["cleaning"]
        )
        if "area" not in frame or not frame.area.between(5, 50000).all():
            raise ValueError("Diện tích cần nằm trong miền 5–50.000 m².")
        return pd.DataFrame(
            np.exp(self.predict_clean(frame)),
            columns=["price_vnd", "lower_vnd", "upper_vnd"],
        )
