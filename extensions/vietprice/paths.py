"""Locations shared by the research commands and the inference API."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = Path(os.getenv("VIETPRICE_RUNS", REPO / "runs")).expanduser().resolve()
PRIOR = RUNS / "improved-01"
STACK = RUNS / "vietprice-stack"
HYBRID = RUNS / "vietprice-hybrid"
