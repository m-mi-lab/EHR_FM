"""The fixed sample of 8,000 held-out admissions per task on which every paired comparison is made,
the donor of each row for swapped demographic prefixes, and the patient bootstrap.
    python -m src.experiments.sample --make
"""

import argparse
import hashlib
import json

import numpy as np

from src import config, paths
from src.experiments.files import save_npz, write_json

TASKS = tuple(config.study()["tasks"])
SAMPLE_SIZE = config.study()["sample"]["admissions"]
RESAMPLES = config.study()["sample"]["resamples"]


def seed_int(text):
    """A 64-bit seed from sha256 of the string; Python's own hash differs between processes."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def sample_files(task):
    return paths.SAMPLE / f"{task}.npz", paths.SAMPLE / f"{task}.json"


def draw_rows(task, y, rng):
    """Held-out rows of the sample in their fixed order: mortality keeps every death, the other
    tasks the held-out prevalence."""
    n = SAMPLE_SIZE
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if task == "mortality":
        n_pos = len(positives)
        chosen_positives = positives.copy()
    else:
        n_pos = int(round(n * len(positives) / len(y)))
        chosen_positives = rng.choice(positives, n_pos, replace=False)
    assert n_pos < n and n - n_pos <= len(negatives)
    chosen_negatives = rng.choice(negatives, n - n_pos, replace=False)
    rows = np.concatenate([chosen_positives, chosen_negatives]).astype(np.int64)
    rows = rows[rng.permutation(n)]
    assert len(np.unique(rows)) == n
    return rows


def make_sample(task):
    """Draw the sample of a task and write it; a stored sample must equal the new draw. `w` weights
    each row by the size of its class in the held-out split over its size in the sample."""
    from src.experiments import task_data

    heldout = task_data.heldout_rows(task, task_data.task_dataset(task, "held_out", 512))
    y = heldout["y"].astype(np.int64)
    seed = f"RQ3|subset|{task}|{SAMPLE_SIZE}"
    rows = draw_rows(task, y, np.random.default_rng(seed_int(seed)))
    subject_id = heldout["subject_id"][rows]
    labels = heldout["y"][rows].astype(np.int8)
    in_heldout = {1: int((y == 1).sum()), 0: int((y == 0).sum())}
    in_sample = {1: int(labels.sum()), 0: int((labels == 0).sum())}
    weights = np.where(labels == 1, in_heldout[1] / in_sample[1], in_heldout[0] / in_sample[0])
    arrays = {
        "rows": rows,
        "subject_id": subject_id,
        "hadm_id": heldout["hadm_id"][rows],
        "y": labels,
        "w": weights.astype(np.float64),
        "donor_d0": donors(subject_id, task),
    }
    summary = {
        "task": task,
        "n": SAMPLE_SIZE,
        "n_pos": in_sample[1],
        "n_subjects": int(len(np.unique(subject_id))),
        "n_heldout": int(len(y)),
        "n_pos_heldout": in_heldout[1],
        "seed_str": seed,
        "rows_sha256": array_hash(rows),
        "boot_sha256": array_hash(*patient_bootstrap_rows(subject_id, task=task)),
        "boot_nboot": RESAMPLES,
    }
    npz_file, json_file = sample_files(task)
    if npz_file.exists() and json_file.exists():
        stored = load_sample(task)
        if all(np.array_equal(stored[name], arrays[name]) for name in arrays):
            print(f"sample {task}: existing file identical, kept ({npz_file})", flush=True)
            return
        raise RuntimeError(f"existing sample {npz_file} differs from the new draw: not overwritten")
    save_npz(npz_file, **arrays)
    write_json(json_file, summary)
    print(f"sample {task}: n={SAMPLE_SIZE} n_pos={in_sample[1]} -> {npz_file}", flush=True)


def load_sample(task):
    """The sample's arrays, its summary as `meta` and its size as `n`."""
    npz_file, json_file = sample_files(task)
    assert npz_file.exists() and json_file.exists(), f"no sample at {npz_file}: run --make"
    stored = np.load(npz_file)
    sampled = {name: stored[name] for name in stored.files}
    sampled["meta"] = json.loads(json_file.read_text())
    assert array_hash(sampled["rows"].astype(np.int64)) == sampled["meta"]["rows_sha256"], npz_file
    sampled["n"] = int(len(sampled["rows"]))
    return sampled


def donors(subject_ids, task):
    """For each row, the row of another patient whose demographic prefix it gets when swapped."""
    subjects = np.asarray(subject_ids, dtype=np.int64)
    n = len(subjects)
    assert n >= 2, n
    order = np.random.default_rng(seed_int(f"RQ3|perm|{task}|{n}|0")).permutation(n)
    donor = np.empty(n, dtype=np.int64)
    donor[order] = order[(np.arange(n) + 1) % n]
    swaps = 0
    while True:
        own_patient = np.flatnonzero(subjects[donor] == subjects)
        if own_patient.size == 0:
            break
        k = int(own_patient[0])
        neighbour = (k + 1) % n
        donor[k], donor[neighbour] = donor[neighbour], donor[k]
        swaps += 1
        assert swaps <= 1000, "donor repair did not converge in 1000 swaps"
    assert np.array_equal(np.sort(donor), np.arange(n)), "the donors are not a permutation"
    return donor


def patient_bootstrap_rows(subject_ids, task):
    """The patient bootstrap of a task's sample: for every resample the row indices of as many
    patients as there are, drawn with replacement, each with all of its rows."""
    subjects = np.asarray(subject_ids, dtype=np.int64)
    n = len(subjects)
    seed = seed_int(f"RQ3|boot|{task}|{n}")
    patients, patient_of_row = np.unique(subjects, return_inverse=True)
    rows_by_patient = np.argsort(patient_of_row, kind="stable")
    counts = np.bincount(patient_of_row, minlength=len(patients))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rng = np.random.default_rng(seed)
    resamples = []
    for _ in range(RESAMPLES):
        drawn = rng.integers(0, len(patients), len(patients))
        c = counts[drawn]
        first = np.repeat(starts[drawn], c)
        within = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        resamples.append(rows_by_patient[first + within].astype(np.int64))
    return resamples


def main():
    parser = argparse.ArgumentParser(description="The fixed sample of each task.")
    parser.add_argument("--make", action="store_true")
    if not parser.parse_args().make:
        parser.print_help()
        return
    for task in TASKS:
        make_sample(task)


if __name__ == "__main__":
    main()
