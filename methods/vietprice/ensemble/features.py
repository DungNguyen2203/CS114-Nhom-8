"""Features and offsets shared by experiment training and saved-model inference."""

import re

import numpy as np
import pandas as pd


def design(frame, tabular, svd, enriched):
    x, cats = tabular.transform(frame)
    dense = pd.DataFrame(
        svd, columns=[f"svd_{i}" for i in range(svd.shape[1])], index=x.index
    )
    if enriched:
        x["rooms_per_100m2"] = 100 * x.bedroom_count / x.area
        x["width_depth_ratio"] = x.frontage_width / x.house_depth
        x["district_property"] = (
            x.province_norm + "|" + x.district_norm + "|" + x.property_type_name
        )
        x["province_property"] = x.province_norm + "|" + x.property_type_name
        cats += ["district_property", "province_property"]
        x["beds_per_bath"] = x.bedroom_count / x.bathroom_count.where(
            x.bathroom_count > 0
        )
        text = frame.text_masked.fillna("")
        x["furnished"] = text.str.contains(
            r"full\s*nội\s*thất|đầy\s*đủ\s*nội\s*thất|nội\s*thất\s*đầy\s*đủ",
            flags=re.IGNORECASE,
        ).astype("int8")
        x["without_lift"] = text.str.contains(
            r"không\s+(?:có\s+)?thang\s+máy", flags=re.IGNORECASE
        ).astype("int8")
    return pd.concat([x, dense], axis=1), cats


def offset(frame, target, reference):
    if target == "total":
        return np.zeros(len(frame))
    if target == "unit":
        return np.log(frame.area.to_numpy())
    return reference.predict(frame)
