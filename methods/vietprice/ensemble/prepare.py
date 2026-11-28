import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.config import load_config, resolve_project_paths
from src.data.download import download_dataset_shards
from src.pipelines.prepare_data import run_prepare_data

from ..paths import PRIOR as root
from ..paths import REPO, RUNS

if __name__ == "__main__":
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "raw").mkdir(exist_ok=True)
    cfg = load_config(REPO / "configs/kaggle_full.yaml")
    cfg["runtime"].update(
        profile_name="improved_cpu_seed42", hf_home=str(RUNS / ".cache/huggingface")
    )
    (root / "configs/run.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8"
    )
    shutil.copyfile(
        REPO / "configs/location_aliases_v1.yaml",
        root / "configs/location_aliases_v1.yaml",
    )
    paths = resolve_project_paths(cfg, root=root)
    d = cfg["dataset"]
    manifest = download_dataset_shards(
        RUNS / "source/raw",
        d["repo_id"],
        d["revision"],
        cfg["project"]["rules_version"],
    )
    shards = []
    for i, s in enumerate(manifest["shards"]):
        path = root / "raw" / s["filename"]
        rng = np.random.default_rng(42 + i)
        ids = np.sort(rng.choice(s["num_rows"], s["num_rows"] // 5, replace=False))
        np.save(path.with_suffix(".source_rows.npy"), ids)
        with (
            pq.ParquetFile(s["path"]) as f,
            pq.ParquetWriter(path, f.schema_arrow) as w,
        ):
            offset = 0
            for batch in f.iter_batches(batch_size=16000):
                selected = (
                    ids[
                        np.searchsorted(ids, offset) : np.searchsorted(
                            ids, offset + len(batch)
                        )
                    ]
                    - offset
                )
                w.write_table(pa.Table.from_batches([batch.take(selected)]))
                offset += len(batch)
        shards.append(path)
    summary = run_prepare_data(cfg, paths, raw_shards=shards)
    print(json.dumps(summary["funnel"]))
