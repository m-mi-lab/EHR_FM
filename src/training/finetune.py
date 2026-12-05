"""Fine-tuning of a pretrained model on one task.

    python -m src.training.finetune --model <name> --task <task>

Writes best.pt, result.json and test_preds.npz to <name>_ft/<task> in the checkpoints folder.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import mlflow
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

from src import config, paths
from src.data.dataset import LabelledAdmissions, load_vocab
from src.training.models import build, AMP_DTYPE


def evaluate(m, dl, dev):
    m.eval()
    ys, ps = [], []
    with torch.no_grad():
        for b in dl:
            p = torch.sigmoid(m.forward_clf(b["code"].to(dev), b["mask"].to(dev)))
            ys.append(b["label"].numpy())
            ps.append(p.cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return (
        float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        float(average_precision_score(y, p)),
        y,
        p,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", default=None, help="default: <model>_ft in the checkpoints folder")
    a = ap.parse_args()
    vars(a).update(config.finetune_settings(a.model))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    pretrained = paths.CHECKPOINTS / f"{a.model}_pretrain" / "best.pt"
    if a.out is None:
        a.out = str(paths.CHECKPOINTS / f"{a.model}_ft")
    out = Path(a.out) / a.task
    out.mkdir(parents=True, exist_ok=True)
    itos, _ = load_vocab()
    V = len(itos)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = DataLoader(
        LabelledAdmissions(a.task, "train", a.max_len),
        batch_size=a.bs,
        shuffle=True,
        num_workers=2,
        drop_last=True,
    )
    va = DataLoader(
        LabelledAdmissions(a.task, "tuning", a.max_len),
        batch_size=a.bs,
        num_workers=0,
    )
    te = DataLoader(
        LabelledAdmissions(a.task, "held_out", a.max_len),
        batch_size=a.bs,
        num_workers=0,
    )
    ck = torch.load(pretrained, map_location="cpu")
    m = build(
        ck["arch"],
        V,
        d=ck["d"],
        layers=ck["layers"],
        heads=ck["heads"],
        dropout=a.dropout,
    ).to(dev)
    m.load_state_dict(ck["model"], strict=True)
    pos = float(np.mean(tr.dataset.y))
    w = torch.tensor((1 - pos) / max(pos, 1e-6), device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=w)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    amp_dtype = AMP_DTYPE.get(a.model, torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(a.amp) and amp_dtype == torch.float16)

    mlflow.set_experiment("ehr-finetune")
    mlflow.start_run(run_name=f"{a.model}/{a.task}")
    mlflow.set_tags(
        {
            "model": ck["arch"],
            "task": a.task,
            "stage": "finetune",
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
        }
    )
    mlflow.log_params(
        {
            **vars(a),
            "train_n": len(tr.dataset),
            "val_n": len(va.dataset),
            "test_n": len(te.dataset),
            "prevalence": round(pos, 4),
            "pretrain_d": ck["d"],
            "pretrain_layers": ck["layers"],
            "pretrain_heads": ck["heads"],
        }
    )
    print(
        f"task={a.task} model={ck['arch']} train={len(tr.dataset):,} val={len(va.dataset):,} "
        f"test={len(te.dataset):,} prev={pos:.4f} mlflow_run={mlflow.active_run().info.run_id[:8]}",
        flush=True,
    )

    best, bad, hist = -1, 0, []
    try:
        for ep in range(a.epochs):
            m.train()
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            for i, b in enumerate(tr, 1):
                with torch.cuda.amp.autocast(enabled=bool(a.amp), dtype=amp_dtype):
                    logit = m.forward_clf(b["code"].to(dev), b["mask"].to(dev))
                loss = lossf(logit.float(), b["label"].to(dev)) / a.accum
                scaler.scale(loss).backward()
                if i % a.accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
            auc, ap_, _, _ = evaluate(m, va, dev)
            secs = time.time() - t0
            hist.append({"epoch": ep, "val_auroc": auc, "val_auprc": ap_, "secs": secs})
            mlflow.log_metrics({"val_auroc": auc, "val_auprc": ap_, "epoch_secs": secs}, step=ep)
            print(f"epoch={ep} val_auroc={auc:.4f} val_auprc={ap_:.4f} ({secs:.0f}s)", flush=True)
            if auc > best + 1e-4:
                best, bad = auc, 0
                torch.save(
                    {
                        "model": m.state_dict(),
                        "vocab": V,
                        "d": ck["d"],
                        "layers": ck["layers"],
                        "heads": ck["heads"],
                        "arch": ck["arch"],
                    },
                    out / "best.pt",
                )
                mlflow.log_metric("best_val_auroc", best, step=ep)
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop", flush=True)
                    break
        best_checkpoint = torch.load(out / "best.pt", map_location="cpu")
        m.load_state_dict(best_checkpoint["model"], strict=True)
        auc, ap_, y, p = evaluate(m, te, dev)
    except BaseException as e:
        mlflow.set_tag("stop_reason", f"exception: {type(e).__name__}")
        mlflow.end_run(status="FAILED")
        raise
    res = {
        "task": a.task,
        "model": ck["arch"],
        "test_auroc": auc,
        "test_auprc": ap_,
        "n_test": int(len(y)),
        "prevalence": float(y.mean()),
        "val_best_auroc": best,
        "history": hist,
    }
    (out / "result.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "test_preds.npz", y=y.astype(np.int8), p=p.astype(np.float32))
    mlflow.log_metrics(
        {"test_auroc": auc, "test_auprc": ap_, "val_best_auroc": best, "epochs_run": len(hist)}
    )
    mlflow.log_artifact(str(out / "result.json"))
    mlflow.end_run(status="FINISHED")
    print(f"RESULT {a.task}: test_auroc={auc:.4f} test_auprc={ap_:.4f} n={len(y):,}", flush=True)


if __name__ == "__main__":
    main()
