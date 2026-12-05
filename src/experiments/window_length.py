"""A model scored with its input window cut to each given length, on this test's own sample of
held-out admissions, complete and under random removal (A1); the sample, the fractions and the draws
are in src/conf/config.yaml.
    python -m src.experiments.window_length <model> <task> <len,len,...>
"""

import sys

import numpy as np

from src import config, paths
from src.experiments import sequence_models, task_data
from src.experiments.files import save_npz
from src.training.models import CONTEXT
from src.data.dataset import LabelledAdmissions

TEST = config.study()["window_length"]
DRAWS = config.study()["removal"]["draws"]


def score(net, model, task, window, lookups):
    ds = LabelledAdmissions(task, "held_out", window, with_events=True)
    sampled = np.random.default_rng(TEST["seed"]).choice(
        len(ds), size=TEST["admissions"], replace=False
    )
    arrays = {"idx": np.sort(sampled)}
    rows = [int(row) for row in arrays["idx"]]
    batch_size = 64 if window <= 512 else 16
    for fraction in TEST["fractions"]:
        for draw in range(1 if fraction == 0 else DRAWS):
            auroc, realized, y, p, _ = sequence_models.score_cell(
                net, ds, rows, "A1", fraction, draw, lookups, batch_size
            )
            arrays["y"] = y
            arrays[f"p_{fraction}_{draw}"] = p.astype(np.float32)
            print(
                f"{model} {task} L={window} frac={fraction} draw={draw} "
                f"auroc={auroc:.4f} realized={realized:.3f}",
                flush=True,
            )
    return arrays


def main():
    model, task = sys.argv[1], sys.argv[2]
    windows = [int(length) for length in sys.argv[3].split(",")]
    assert max(windows) <= CONTEXT[model], f"{model} reads at most {CONTEXT[model]} tokens"
    files = {window: paths.WINDOW_LENGTH / f"{model}.{task}.{window}.npz" for window in windows}
    for window in windows:
        if files[window].exists():
            print("exists", files[window])
    todo = [window for window in windows if not files[window].exists()]
    if not todo:
        return
    task_data.assert_cache_ready("held_out")
    lookups = sequence_models.removal_lookups()
    net, _ = sequence_models.load_finetuned(model, task)
    for window in todo:
        save_npz(files[window], **score(net, model, task, window, lookups))


if __name__ == "__main__":
    main()
