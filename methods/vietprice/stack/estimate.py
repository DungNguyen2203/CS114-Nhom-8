"""Command line inference from a raw listing JSON."""

import argparse
import json
from pathlib import Path

from .model import VietPriceStack

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["A", "B"])
    parser.add_argument("listing", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.listing.read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else [payload]
    print(
        VietPriceStack(args.scenario)
        .predict(rows)
        .to_json(orient="records", force_ascii=False)
    )
