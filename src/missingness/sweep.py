"""The sweep of one fine-tuned model over the removal orders, on the full held-out split.

    python -m src.missingness.sweep --model <name> --task <task> --ckpt <fine-tuned best.pt>

Writes <task>.event.json in the model's folder of the sweep results: one row per order and
fraction removed, with the AUROC, its bootstrap interval and the loss against the complete record.
"""

import argparse
import json
import os
from pathlib import Path

import mlflow
import numpy as np
import torch

from src import config, paths
from src.data.dataset import LabelledAdmissions, load_vocab
from src.missingness.orders import ORDERS, token_lookups
from src.missingness.scoring import bootstrap_aurocs, score_cell
from src.training.models import CONTEXT, load_finetuned

RESAMPLES = config.study()["sample"]["resamples"]
RESAMPLE_SEED = 12345
FRACTIONS = [0.0] + config.study()["removal"]["fractions"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ckpt", default=None, help="default: the task's fine-tuned best.pt")
    parser.add_argument("--out", default=str(paths.SWEEPS))
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="score only the first admissions; default: the whole held-out split",
    )
    parser.add_argument("--draws", type=int, default=config.study()["removal"]["draws"])
    parser.add_argument(
        "--tf32",
        type=int,
        default=0,
        help="1 = TF32 matrix products; 0 = plain 32-bit",
    )
    parser.add_argument(
        "--orders", default=",".join(ORDERS), help="removal orders, by id, separated by commas"
    )
    return parser.parse_args()


def scored_before_restart(partial_file, checkpoint_id, n_records, draws):
    """Rows and complete-record resamples that an interrupted run of the same checkpoint, records
    and draws left behind."""
    if not partial_file.exists():
        return {}, {}
    try:
        stored = json.loads(partial_file.read_text())
        same_run = (
            stored.get("checkpoint_id") == checkpoint_id
            and stored.get("n") == n_records
            and stored.get("draws") == draws
        )
        if not same_run:
            print(
                f"ignoring {partial_file}: written for a different checkpoint, split or draw count",
                flush=True,
            )
            return {}, {}
        done = {(row["family"], row["frac"]): row for row in stored["rows"]}
        complete = {k: np.asarray(v) for k, v in stored["complete_resamples"].items()}
        print(f"resuming from {partial_file}: {len(done)} cells already scored", flush=True)
        return done, complete
    except Exception as error:
        print(f"ignoring unreadable {partial_file}: {error}", flush=True)
        return {}, {}


def interval(values):
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def assert_complete_record_agrees(rows, done):
    """With nothing removed every order must give the same AUROC; returns the distinct values."""
    complete = {row["family"]: row["auroc"] for row in rows if row["frac"] == 0}
    fresh = sorted(set(round(v, 6) for k, v in complete.items() if (k, 0.0) not in done))
    assert len(fresh) <= 1, f"the orders disagree on the complete record in this run: {fresh}"
    values = sorted(set(round(v, 6) for v in complete.values()))
    assert (
        values[-1] - values[0] <= 2e-3
    ), f"the complete record differs across the restart: {values}"
    print(
        f"every order gives the same AUROC on the complete record: {values[0]:.4f}"
        + (f" (spread {values[-1] - values[0]:.1e} across the restart)" if len(values) > 1 else ""),
        flush=True,
    )
    return values


def log_to_mlflow(args, rows, result_file, order_ids, names_hash, n_records, complete_auroc):
    mlflow.set_experiment("ehr-sweep")
    with mlflow.start_run(run_name=f"{args.model}/{args.task}"):
        mlflow.set_tags({"model": args.model, "task": args.task, "stage": "sweep"})
        mlflow.log_params(
            {
                "model": args.model,
                "task": args.task,
                "draws": args.draws,
                "resamples": RESAMPLES,
                "n_records": int(n_records),
                "orders": ",".join(order_ids),
                "ckpt_sha": names_hash,
                "tf32": int(args.tf32),
            }
        )
        mlflow.log_metric("complete_record_auroc", complete_auroc)
        for row in rows:
            step = int(round(row["realized"] * 100))
            mlflow.log_metrics(
                {
                    f"{row['family']}_auroc": row["auroc"],
                    f"{row['family']}_loss": row["delta_auroc"],
                },
                step=step,
            )
        mlflow.log_artifact(str(result_file))


def main():
    args = parse_args()
    order_ids = args.orders.split(",")
    orders = [ORDERS[order_id] for order_id in order_ids]
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    max_len = CONTEXT[args.model]
    if args.ckpt is None:
        args.ckpt = paths.CHECKPOINTS / f"{args.model}_ft" / args.task / "best.pt"
    folder = Path(args.out) / args.model
    folder.mkdir(parents=True, exist_ok=True)
    result_file = folder / f"{args.task}.event.json"
    partial_file = folder / (result_file.name + ".partial")

    itos, stoi = load_vocab()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, names_hash = load_finetuned(args.ckpt, device)
    dataset = LabelledAdmissions(args.task, "held_out", max_len, args.limit, with_events=True)
    lookups = token_lookups(itos, stoi)
    n_records = len(dataset)
    resamples = np.random.default_rng(RESAMPLE_SEED).integers(
        0, n_records, size=(RESAMPLES, n_records)
    )

    checkpoint_id = f"{names_hash}:{os.path.getsize(args.ckpt)}:{int(os.path.getmtime(args.ckpt))}"
    done, complete_resamples = scored_before_restart(
        partial_file, checkpoint_id, n_records, args.draws
    )
    rows, complete_auroc = [], {}

    def save_partial():
        partial_file.write_text(
            json.dumps(
                {
                    "checkpoint_id": checkpoint_id,
                    "n": n_records,
                    "draws": args.draws,
                    "rows": rows,
                    "complete_resamples": {k: v.tolist() for k, v in complete_resamples.items()},
                }
            )
        )

    for order in orders:
        for fraction in FRACTIONS:
            if (order.id, fraction) in done:
                row = dict(done[(order.id, fraction)], scored_before_restart=True)
                rows.append(row)
                if fraction == 0:
                    complete_auroc[order.id] = row["auroc"]
                continue
            aurocs, auprcs, shares, predictions = [], [], [], []
            for draw in range(1 if fraction == 0 else args.draws):
                auroc, auprc, share, y, p = score_cell(
                    model,
                    dataset,
                    device,
                    order,
                    fraction,
                    draw,
                    lookups,
                    batch_size=config.models()[args.model]["eval_batch_size"],
                    max_len=max_len,
                )
                aurocs.append(auroc)
                auprcs.append(auprc)
                shares.append(share)
                predictions.append(p)
            resampled = np.mean([bootstrap_aurocs(y, p, resamples) for p in predictions], axis=0)
            ci_lo, ci_hi = interval(resampled)
            if fraction == 0:
                complete_resamples[order.id] = resampled
            loss_lo, loss_hi = interval(complete_resamples[order.id] - resampled)
            row = {
                "family": order.id,
                "regime": order.regime,
                "protocol": "event",
                "frac": fraction,
                "beta": order.beta,
                "auroc": float(np.mean(aurocs)),
                "auroc_sd": float(np.std(aurocs)),
                "auprc": float(np.mean(auprcs)),
                "realized": float(np.mean(shares)),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "n_boot": RESAMPLES,
                "delta_ci_lo": loss_lo,
                "delta_ci_hi": loss_hi,
                "n": int(n_records),
                "ckpt_sha": names_hash,
                "task": args.task,
                "model": args.model,
            }
            if fraction == 0:
                complete_auroc[order.id] = row["auroc"]
            row["delta_auroc"] = complete_auroc[order.id] - row["auroc"]
            rows.append(row)
            print(
                f"  {order.id} removed={fraction:.2f} auroc={row['auroc']:.4f} "
                f"[{ci_lo:.4f},{ci_hi:.4f}] realized={row['realized']:.3f} "
                f"loss={row['delta_auroc']:+.4f} [{loss_lo:+.4f},{loss_hi:+.4f}]",
                flush=True,
            )
            save_partial()

    values = assert_complete_record_agrees(rows, done)
    result_file.write_text(json.dumps(rows, indent=2))
    partial_file.unlink(missing_ok=True)
    print(
        f"wrote {result_file}  ({len(rows)} cells, model={args.model}, tf32={args.tf32})",
        flush=True,
    )
    log_to_mlflow(args, rows, result_file, order_ids, names_hash, n_records, values[0])


if __name__ == "__main__":
    main()
