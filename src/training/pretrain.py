"""Pretraining: masked tokens for the bidirectional models, the next token for the causal ones.

    python -m src.training.pretrain --model <name>     (every setting comes from src/conf)

Writes best.pt, last.pt and history.json to <name>_pretrain in the checkpoints folder and logs to MLflow.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import numpy as np
import mlflow
from torch.utils.data import DataLoader

from src import config, paths
from src.data.dataset import PretrainingWindows, load_vocab, PREFIX_LEN, MASK_TOKEN
from src.training.models import build, MODEL_CLASS, AMP_DTYPE

QUICK_VAL_WINDOWS = 1024


def mask_tokens(code, mask, mask_id, p=0.15):
    """Mask a random share p of the tokens behind the prefix; only those are predicted."""
    targets = code.clone()
    sel = (torch.rand_like(code, dtype=torch.float) < p) & (mask == 1)
    sel[:, :PREFIX_LEN] = False
    targets[~sel] = -100
    inp = code.clone()
    inp[sel] = mask_id
    return inp, targets


def shift_tokens(code, mask):
    """Next-token targets; the prefix positions are read as context and carry no loss."""
    targets = code.clone()
    targets[:, :-1] = code[:, 1:]
    targets[:, -1] = -100
    targets[mask == 0] = -100
    targets[:, :PREFIX_LEN] = -100
    return code, targets


def _atomic_save(obj, path):
    """Save to <path>.tmp and rename, so no reader sees a half-written file.

    A checkpoint this process still has memory-mapped keeps its inode; truncating it would crash.
    """
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODEL_CLASS))
    ap.add_argument(
        "--out", default=None, help="default: <model>_pretrain in the checkpoints folder"
    )
    ap.add_argument(
        "--resume",
        type=int,
        default=0,
        help="continue from <out>/last.pt (model, optimizer, schedulers, scaler, RNG, epoch)",
    )
    a = ap.parse_args()
    vars(a).update(config.pretrain_settings(a.model))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.out is None:
        a.out = str(paths.CHECKPOINTS / f"{a.model}_pretrain")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    itos, stoi = load_vocab()
    V = len(itos)
    MASK_ID = stoi[MASK_TOKEN]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_ds = PretrainingWindows("train", a.max_len, windows="random", seed=a.seed)
    tr = DataLoader(
        tr_ds,
        batch_size=a.bs,
        shuffle=True,
        num_workers=int(os.environ.get("N_WORKERS", 4)),
        drop_last=True,
        persistent_workers=False,
    )
    va = DataLoader(
        PretrainingWindows("tuning", a.max_len, windows="to_end"),
        batch_size=a.bs,
        num_workers=min(2, int(os.environ.get("N_WORKERS", 4))),
    )
    qv = DataLoader(
        torch.utils.data.Subset(va.dataset, range(min(QUICK_VAL_WINDOWS, len(va.dataset)))),
        batch_size=a.bs,
        num_workers=0,
    )
    m = build(a.model, V, d=a.d, layers=a.layers, heads=a.heads, dropout=a.dropout).to(dev)
    causal = m.causal
    objective = (
        (lambda c, k: shift_tokens(c, k)) if causal else (lambda c, k: mask_tokens(c, k, MASK_ID))
    )
    opt = torch.optim.AdamW(
        m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, a.beta2), eps=a.adam_eps
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=a.lr_patience, min_lr=a.min_lr
    )
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / max(a.warmup, 1)))
    amp_dtype = AMP_DTYPE.get(a.model, torch.float16)
    if amp_dtype == torch.bfloat16 and dev == "cuda" and not torch.cuda.is_bf16_supported():
        a.amp = 0
    scaler = torch.cuda.amp.GradScaler(enabled=bool(a.amp) and amp_dtype == torch.float16)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=-100)

    def evaluate(loader):
        """Mean loss over a loader, with the masking re-seeded so that the same positions are
        scored every time; the random state of training is restored afterwards."""
        m.eval()
        vt = vn = 0
        with torch.no_grad(), torch.random.fork_rng(devices=[0] if dev == "cuda" else []):
            torch.manual_seed(a.seed)
            for b in loader:
                code, mask = b["code"].to(dev), b["mask"].to(dev)
                inp, targets = objective(code, mask)
                with torch.cuda.amp.autocast(enabled=bool(a.amp), dtype=amp_dtype):
                    vt += lossf(
                        m.token_logits(inp, mask).float().reshape(-1, V), targets.reshape(-1)
                    ).item()
                vn += 1
        m.train()
        return vt / max(vn, 1)

    nparam = sum(q.numel() for q in m.parameters())

    mlflow.set_experiment("ehr-pretrain")
    mlflow.set_system_metrics_sampling_interval(
        int(os.environ.get("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", 60))
    )
    mlflow.start_run(run_name=a.model, log_system_metrics=True)
    mlflow.set_tags(
        {
            "model": a.model,
            "objective": "next-token" if causal else "MLM",
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "?"),
            "stage": "pretrain",
        }
    )
    mlflow.log_params(
        {
            **vars(a),
            "params_M": round(nparam / 1e6, 1),
            "vocab": V,
            "train_windows_per_epoch": len(tr.dataset),
            "train_tokens": tr_ds.corpus.n_tokens,
            "val_n": len(va.dataset),
            "objective": "next-token" if causal else "MLM",
            "window_sampling": "random",
            "prefix_len": PREFIX_LEN,
        }
    )
    print(
        f"model={a.model} causal={causal} objective={'next-token' if causal else 'MLM'} "
        f"mlflow_run={mlflow.active_run().info.run_id[:8]}",
        flush=True,
    )
    print(
        f"vocab={V} train_windows={len(tr.dataset):,} train_tokens={tr_ds.corpus.n_tokens:,} val={len(va.dataset):,} device={dev} "
        f"params={nparam/1e6:.1f}M d={a.d} L={a.layers} H={a.heads} ctx={a.max_len} bs={a.bs}x{a.accum} "
        f"amp={bool(a.amp)}:{str(amp_dtype).split('.')[-1]} dropout={a.dropout} wd={a.wd}",
        flush=True,
    )

    best, bad, hist, gstep, stop = 1e9, 0, [], 0, "epoch cap reached"
    start_ep = 0
    if a.resume and (
        (out / "last.pt").exists()
        or ((out / "best.pt").exists() and (out / "history.json").exists())
    ):
        ck = None
        if (out / "last.pt").exists():
            try:
                ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False, mmap=True)
            except Exception as e:
                print(
                    f"last.pt unreadable ({type(e).__name__}: {e}); falling back to best.pt + history.json",
                    flush=True,
                )
        else:
            print("no last.pt; resuming from best.pt and history.json", flush=True)
        if ck is not None:
            m.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            warm.load_state_dict(ck["warm"])
            scaler.load_state_dict(ck["scaler"])
            for st in opt.state.values():
                for k, v in list(st.items()):
                    if torch.is_tensor(v) and v.device.type == "cpu":
                        st[k] = v.clone()
            best, bad, hist, gstep, start_ep = (
                ck["best"],
                ck["bad"],
                list(ck["hist"]),
                ck["gstep"],
                ck["epoch"] + 1,
            )
            torch.set_rng_state(ck["rng_cpu"].clone())
            np.random.set_state(ck["rng_np"])
            if dev == "cuda":
                torch.cuda.set_rng_state(ck["rng_cuda"].clone())
            mlflow.log_params({"resumed_from_epoch": ck["epoch"]})
            print(
                f"RESUMED from epoch {ck['epoch']} (best {best:.4f}, gstep {gstep}, lr {opt.param_groups[0]['lr']:.2e})",
                flush=True,
            )
            del ck
        elif (out / "best.pt").exists() and (out / "history.json").exists():
            bk = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            m.load_state_dict(bk["model"], strict=True)
            del bk
            hist = json.loads((out / "history.json").read_text())
            last = hist[-1]
            best = min(h["val_loss"] for h in hist)
            start_ep = last["epoch"] + 1
            gstep = start_ep * (len(tr) // a.accum)
            for g in opt.param_groups:
                g["lr"] = last["lr"]
            mlflow.log_params({"resumed_from_epoch": last["epoch"], "resumed_from_best_pt": 1})
            print(
                f"RESUMED from best.pt at epoch {last['epoch']} (best {best:.4f}, lr {last['lr']:.2e}); "
                f"optimizer moments and plateau counters restarted, weights are the best epoch's",
                flush=True,
            )
        else:
            raise RuntimeError("last.pt is unreadable and no best.pt/history.json to fall back on")
    try:
        for ep in range(start_ep, a.epochs):
            m.train()
            t0 = time.time()
            tot = n = 0
            tr_ds.set_epoch(ep)
            opt.zero_grad(set_to_none=True)
            micro = 0
            win = 0.0
            win_n = 0
            gn_win = 0.0
            gn_n = 0
            skip_win = 0
            tok_win = 0
            t_win = time.time()
            for b in tr:
                code, mask = b["code"].to(dev), b["mask"].to(dev)
                inp, targets = objective(code, mask)
                with torch.cuda.amp.autocast(enabled=bool(a.amp), dtype=amp_dtype):
                    logits = m.token_logits(inp, mask)
                    loss = lossf(logits.float().reshape(-1, V), targets.reshape(-1))
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"non-finite loss at epoch {ep} step {n} (model={a.model}, amp={amp_dtype})"
                    )
                scaler.scale(loss / a.accum).backward()
                tot += loss.item()
                n += 1
                micro += 1
                win += loss.item()
                win_n += 1
                tok_win += int(mask.sum())
                if micro % a.accum == 0:
                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
                    if math.isfinite(gn):
                        gn_win += gn
                        gn_n += 1
                    else:
                        skip_win += 1
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    if gstep < a.warmup:
                        warm.step()
                    gstep += 1
                    if gstep % a.log_every == 0:
                        now = time.time()
                        live = {
                            "train_loss_step": win / max(win_n, 1),
                            "train_ppl_step": float(np.exp(win / max(win_n, 1))),
                            "lr_step": opt.param_groups[0]["lr"],
                            "grad_norm": gn_win / max(gn_n, 1),
                            "amp_skipped_steps": skip_win,
                            "tokens_per_sec": tok_win / max(now - t_win, 1e-6),
                            "epoch_progress": ep + micro / len(tr),
                        }
                        if scaler.is_enabled():
                            live["amp_scale"] = scaler.get_scale()
                        mlflow.log_metrics(live, step=gstep)
                        win = 0.0
                        win_n = 0
                        gn_win = 0.0
                        gn_n = 0
                        skip_win = 0
                        tok_win = 0
                        t_win = now
                    if gstep % a.val_every == 0:
                        qvl = evaluate(qv)
                        mlflow.log_metrics(
                            {"val_loss_step": qvl, "val_ppl_step": float(np.exp(qvl))}, step=gstep
                        )
            trl, val = tot / max(n, 1), evaluate(va)
            sched.step(val)
            cur_lr = opt.param_groups[0]["lr"]
            secs = time.time() - t0
            hist.append(
                {
                    "epoch": ep,
                    "train_loss": trl,
                    "val_loss": val,
                    "val_ppl": float(np.exp(val)),
                    "lr": cur_lr,
                    "secs": secs,
                }
            )
            mlflow.log_metrics(
                {
                    "train_loss": trl,
                    "train_ppl": float(np.exp(trl)),
                    "val_loss": val,
                    "val_ppl": float(np.exp(val)),
                    "lr": cur_lr,
                    "epoch_secs": secs,
                    "epoch": ep,
                },
                step=gstep,
            )
            print(
                f"epoch={ep} train_loss={trl:.4f} val_loss={val:.4f} val_ppl={np.exp(val):.2f} "
                f"lr={cur_lr:.2e} ({secs:.0f}s)",
                flush=True,
            )
            (out / "history.json").write_text(json.dumps(hist, indent=2))
            mlflow.log_artifact(str(out / "history.json"))
            if val < best - 1e-4:
                best, bad = val, 0
                _atomic_save(
                    {
                        "model": m.state_dict(),
                        "vocab": V,
                        "d": a.d,
                        "layers": a.layers,
                        "heads": a.heads,
                        "arch": a.model,
                    },
                    out / "best.pt",
                )
                mlflow.log_metric("best_val_loss", best, step=gstep)
                print(f"  saved best val_loss={best:.4f}", flush=True)
            else:
                bad += 1
                if bad >= a.patience:
                    stop = f"no improvement for {a.patience} epochs (best {best:.4f} at epoch {ep - bad})"
                    break
            if opt.param_groups[0]["lr"] <= a.min_lr * 1.01 and bad >= a.lr_patience:
                stop = (
                    f"LR floor {a.min_lr:.1e} reached with no recent improvement (best {best:.4f})"
                )
                break
            _atomic_save(
                {
                    "model": m.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "warm": warm.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best": best,
                    "bad": bad,
                    "hist": hist,
                    "gstep": gstep,
                    "epoch": ep,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_np": np.random.get_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if dev == "cuda" else None,
                },
                out / "last.pt",
            )
    except BaseException as e:
        mlflow.set_tag("stop_reason", f"exception: {type(e).__name__}")
        mlflow.end_run(status="FAILED")
        raise
    print(f"stopped: {stop}", flush=True)
    mlflow.set_tag("stop_reason", stop)
    mlflow.log_metrics(
        {
            "final_best_val_loss": best,
            "final_best_val_ppl": float(np.exp(best)),
            "epochs_run": len(hist),
        }
    )
    mlflow.log_artifact(str(out / "history.json"))
    mlflow.end_run(status="FINISHED")
    print("PRETRAIN DONE best_val_loss=%.4f" % best, flush=True)


if __name__ == "__main__":
    main()
