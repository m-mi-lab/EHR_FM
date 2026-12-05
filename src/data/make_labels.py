"""Task labels with a prediction time on the clock: python -m src.data.make_labels

mortality (death in hospital) and los_gt_7d (stay longer than 7 days) are predicted 24 h after
admission, and a stay is kept only if that time lies strictly inside it; readmit_30d (admitted
again within 30 days) is predicted at discharge.

Existing label files are kept: every stored prediction names an admission by its row in them.
REBUILD_LABELS=1 writes them again.
"""

import glob
import json
import os
import sys

import polars as pl

from src import paths

if (paths.LABELS / "summary.json").exists() and os.environ.get("REBUILD_LABELS") != "1":
    print(f"skip the labels: {paths.LABELS} holds them (REBUILD_LABELS=1 writes them again)")
    sys.exit(0)
paths.LABELS.mkdir(parents=True, exist_ok=True)
GAP_H = 24

adm = (
    pl.read_csv(paths.hosp_table("admissions"), try_parse_dates=True)
    .select("subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag")
    .drop_nulls(["admittime", "dischtime"])
    .sort(["subject_id", "admittime"])
)
print("admissions:", format(adm.height, ","))

adm = adm.with_columns(
    [
        (pl.col("dischtime") - pl.col("admittime")).dt.total_hours().alias("los_h"),
        (pl.col("admittime") + pl.duration(hours=GAP_H)).alias("cut_early"),
        pl.col("admittime").shift(-1).over("subject_id").alias("next_admit"),
    ]
)
adm = adm.with_columns(
    [
        ((pl.col("next_admit") - pl.col("dischtime")).dt.total_days() <= 30)
        .fill_null(False)
        .cast(pl.Int8)
        .alias("readmit_30d"),
        (pl.col("los_h") > 7 * 24).cast(pl.Int8).alias("los_gt_7d"),
        pl.col("hospital_expire_flag").cast(pl.Int8).alias("mortality"),
    ]
)

splits = {}
for sp in ("train", "tuning", "held_out"):
    fs = sorted(glob.glob(str(paths.CORPUS / f"tokenization/event_seqs/{sp}/*.parquet")))
    ids = pl.scan_parquet(fs).select("subject_id").collect()["subject_id"].to_list()
    for i in ids:
        splits[i] = sp
print("tokenized subjects:", format(len(splits), ","))
sp_df = pl.DataFrame({"subject_id": list(splits.keys()), "split": list(splits.values())})

adm = adm.join(sp_df, on="subject_id", how="inner")
print("admissions for tokenized subjects:", format(adm.height, ","))

tasks = {}
early = adm.filter(pl.col("cut_early") < pl.col("dischtime"))
print(f"stays surviving the {GAP_H}h cutoff (cutoff < discharge):", format(early.height, ","))
for t in ("mortality", "los_gt_7d"):
    tasks[t] = early.select(
        "subject_id",
        "hadm_id",
        "split",
        pl.col("cut_early").alias("prediction_time"),
        pl.col(t).alias("label"),
    )
tasks["readmit_30d"] = adm.select(
    "subject_id",
    "hadm_id",
    "split",
    pl.col("dischtime").alias("prediction_time"),
    pl.col("readmit_30d").alias("label"),
)

summary = {}
for t, df in tasks.items():
    df.write_parquet(paths.LABELS / f"{t}.parquet")
    per = {
        sp: int(df.filter(pl.col("split") == sp).height) for sp in ("train", "tuning", "held_out")
    }
    prev = float(df["label"].mean())
    summary[t] = {"n": int(df.height), "prevalence": round(prev, 4), "per_split": per}
    print(f"  {t:12s} n={df.height:>8,}  prevalence={prev:.4f}  {per}")
(paths.LABELS / "summary.json").write_text(json.dumps(summary, indent=2))
print("\nwrote", paths.LABELS)
