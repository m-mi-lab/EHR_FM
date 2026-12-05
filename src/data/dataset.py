"""Datasets over the tokenised MIMIC-IV corpus: pretraining windows and labelled admissions.

Every sample is a demographic prefix of five tokens (gender, race, marital status, age tens,
age units) followed by a window of the patient's timeline. The prefix is never masked, predicted
or removed. Imported, never run.
"""

import glob
import hashlib
import json
import os
import time

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from src import paths

PAD = 0
MASK_TOKEN = "[MASK]"
PREFIX_LEN = 5

GENDERS = ("F", "M", "UNKNOWN")
RACES = ("WHITE", "BLACK", "HISPANIC", "ASIAN", "OTHER", "UNKNOWN")
MARITALS = ("MARRIED", "SINGLE", "WIDOWED", "DIVORCED", "UNKNOWN")


def collapse_race(s):
    """Map the 33 race strings of MIMIC-IV to the six groups of RACES."""
    if s is None:
        return "UNKNOWN"
    s = s.upper()
    if s.startswith(("UNKNOWN", "UNABLE", "PATIENT DECLINED")):
        return "UNKNOWN"
    if s.startswith("HISPANIC"):
        return "HISPANIC"
    head = s.split(" - ")[0].split("/")[0].strip()
    return head if head in ("WHITE", "BLACK", "ASIAN") else "OTHER"


def load_vocab():
    """(itos, stoi): id 0 is padding, then the corpus codes, then [MASK] and the prefix tokens."""
    v = pl.read_parquet(paths.CORPUS / "metadata/codes.parquet")["code"].to_list()
    extra = (
        [MASK_TOKEN]
        + [f"GENDER//{g}" for g in GENDERS]
        + [f"RACE//{r}" for r in RACES]
        + [f"MARITAL//{m}" for m in MARITALS]
        + [f"AGE_T1//{i}" for i in range(10)]
        + [f"AGE_T2//{i}" for i in range(10)]
    )
    itos = ["[PAD]"] + v + extra
    return itos, {c: i for i, c in enumerate(itos)}


_DEMOGRAPHICS = None


def _demographics(stoi):
    """subject_id -> (gender id, race id, marital id, birth year), read once and kept in _DEMOGRAPHICS.

    Race and marital status are the most frequent value over the subject's admissions; a tie
    goes to the alphabetically first value, so every process builds the same table.
    """
    global _DEMOGRAPHICS
    if _DEMOGRAPHICS is not None:
        return _DEMOGRAPHICS
    pat = pl.read_csv(
        paths.hosp_table("patients"),
        columns=["subject_id", "gender", "anchor_age", "anchor_year"],
        infer_schema_length=100000,
    )
    adm = pl.read_csv(
        paths.hosp_table("admissions"),
        columns=["subject_id", "race", "marital_status"],
        infer_schema_length=100000,
    )
    adm = adm.with_columns(
        pl.col("race").map_elements(collapse_race, return_dtype=pl.Utf8).alias("race"),
        pl.col("marital_status").fill_null("UNKNOWN"),
    )
    mode = adm.group_by("subject_id").agg(
        pl.col("race").mode().sort().first().alias("race"),
        pl.col("marital_status").mode().sort().first().alias("marital"),
    )
    df = pat.join(mode, on="subject_id", how="left").with_columns(
        pl.col("race").fill_null("UNKNOWN"),
        pl.col("marital").fill_null("UNKNOWN"),
        (pl.col("anchor_year") - pl.col("anchor_age")).alias("birth_year"),
    )
    out = {}
    for sid, g, r, m, by in zip(
        df["subject_id"], df["gender"], df["race"], df["marital"], df["birth_year"]
    ):
        g = g if g in GENDERS else "UNKNOWN"
        m = m if m in MARITALS else "UNKNOWN"
        out[int(sid)] = (stoi[f"GENDER//{g}"], stoi[f"RACE//{r}"], stoi[f"MARITAL//{m}"], int(by))
    _DEMOGRAPHICS = out
    return out


def age_tokens(age_years, stoi):
    """Token ids of the tens and the units digit of an age clipped to [0, 99]."""
    a = int(min(max(age_years, 0.0), 99.0))
    return stoi[f"AGE_T1//{a // 10}"], stoi[f"AGE_T2//{a % 10}"]


class _Corpus:
    """One split as flat arrays: tokens, per-subject offsets, per-event offsets and event times.

    The full split is cached under <corpus>/cache/<split>/ and memory-mapped, so the processes on
    one host share one copy. The first process builds the cache and the others wait for it.
    """

    _NAMES = ("flat", "sub_off", "subject_id", "evoff_flat", "evoff_idx", "times_flat")

    def __init__(self, split):
        files = sorted(glob.glob(str(paths.CORPUS / f"tokenization/event_seqs/{split}/*.parquet")))
        cache = paths.CORPUS / "cache" / split
        meta = json.dumps([[os.path.basename(f), os.path.getsize(f)] for f in files])
        self._wait_or_build(cache, meta, files, split)
        self._load_cache(cache)
        self.n_tokens = int(self.sub_off[-1])

    def _wait_or_build(self, cache, meta, files, split):
        done, building = cache / "meta.json", cache / ".building"
        if done.exists() and done.read_text() == meta:
            return
        cache.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(building, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            print(
                f"corpus cache for {split!r} is being built by another process; waiting", flush=True
            )
            while not (done.exists() and done.read_text() == meta):
                time.sleep(10)
                if not building.exists() and not done.exists():
                    return self._wait_or_build(cache, meta, files, split)
            return
        try:
            print(f"building corpus cache for {split!r} at {cache}", flush=True)
            self._build(files, split)
            evoff_idx = np.zeros(len(self.ev_off) + 1, dtype=np.int64)
            np.cumsum([len(o) for o in self.ev_off], out=evoff_idx[1:])
            arrays = {
                "flat": self.flat,
                "sub_off": self.sub_off,
                "subject_id": self.subject_id,
                "evoff_flat": np.concatenate(self.ev_off),
                "evoff_idx": evoff_idx,
                "times_flat": np.concatenate(self.times),
            }
            for k, v in arrays.items():
                np.save(cache / f"{k}.npy", v)
            done.write_text(meta)
        finally:
            building.unlink(missing_ok=True)

    @staticmethod
    def _preread(path, chunk=1 << 24):
        """Read the file once so that it is in the page cache before it is memory-mapped.

        On a network filesystem one streaming read is fast and thousands of page faults are not.
        """
        with open(path, "rb") as fh:
            while fh.read(chunk):
                pass

    def _load_cache(self, cache):
        if not os.environ.get("SKIP_PREREAD"):
            for k in self._NAMES:
                self._preread(cache / f"{k}.npy")
        a = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in self._NAMES}
        self.flat, self.sub_off, self.subject_id = a["flat"], a["sub_off"], a["subject_id"]
        idx, eo, tf = a["evoff_idx"], a["evoff_flat"], a["times_flat"]
        n = len(self.sub_off) - 1
        self.ev_off = [eo[idx[i] : idx[i + 1]] for i in range(n)]
        self.times = [tf[idx[i] - i : idx[i + 1] - (i + 1)] for i in range(n)]

    def _build(self, files, split):
        sc_files = sorted(glob.glob(str(paths.CORPUS / f"tokenization/schemas/{split}/*.parquet")))
        ev = pl.read_parquet(files)
        sc = pl.read_parquet(sc_files, columns=["subject_id", "time"])
        df = ev.join(sc, on="subject_id", how="inner")
        self.subject_id = df["subject_id"].to_numpy()
        n = df.height
        ev_lens = df.select(pl.col("code").list.eval(pl.element().list.len()).alias("l"))["l"]
        self.ev_off = [None] * n
        self.times = [None] * n
        sub_tok = np.zeros(n, dtype=np.int64)
        for i in range(n):
            l = np.asarray(ev_lens[i].to_list(), dtype=np.int64)
            o = np.zeros(len(l) + 1, dtype=np.int64)
            np.cumsum(l, out=o[1:])
            self.ev_off[i] = o
            sub_tok[i] = o[-1]
        self.sub_off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(sub_tok, out=self.sub_off[1:])
        self.flat = np.zeros(int(self.sub_off[-1]), dtype=np.int32)
        col, tcol = df["code"], df["time"]
        for i in range(n):
            if sub_tok[i]:
                self.flat[self.sub_off[i] : self.sub_off[i + 1]] = np.fromiter(
                    (c for e in col[i].to_list() for c in e), dtype=np.int32, count=int(sub_tok[i])
                )
            self.times[i] = np.array(tcol[i].to_list(), dtype="datetime64[us]")

    def __len__(self):
        return len(self.sub_off) - 1

    def time_at(self, j, local_tok, after=None):
        """Time of the event that holds subject j's local_tok-th token, skipping ahead to the
        first event later than `after`. `after` is the birth time: MEDS_BIRTH is an event of the
        timeline, so a window that begins at the start of the record would otherwise give age 0.
        """
        e = int(np.searchsorted(self.ev_off[j], local_tok, side="right")) - 1
        e = max(e, 0)
        t = self.times[j]
        if after is not None:
            k = int(np.searchsorted(t[e:], after, side="right"))
            if e + k < len(t):
                return t[e + k]
        return t[e]


def _birth(demo, sid):
    """A time 180 days into the birth year, after MEDS_BIRTH; None if the year is unknown."""
    by = demo.get(int(sid), (0, 0, 0, None))[3]
    return None if by is None else np.datetime64(f"{by}-01-01", "us") + np.timedelta64(180, "D")


def _prefix(demo, stoi, sid, t_start):
    """The five prefix token ids, with the age at t_start (age 0 if it cannot be computed)."""
    g, r, m, by = demo.get(
        int(sid), (stoi["GENDER//UNKNOWN"], stoi["RACE//UNKNOWN"], stoi["MARITAL//UNKNOWN"], None)
    )
    if by is None or t_start is None:
        a1, a2 = stoi["AGE_T1//0"], stoi["AGE_T2//0"]
    else:
        yrs = (t_start - np.datetime64(f"{by}-01-01", "us")) / np.timedelta64(1, "D") / 365.25
        a1, a2 = age_tokens(float(yrs), stoi)
    return np.array([g, r, m, a1, a2], dtype=np.int64)


def _pack(prefix, x, max_len):
    """The prefix followed by the last tokens of x that fit, padded on the right to max_len."""
    out = np.zeros(max_len, dtype=np.int64)
    out[:PREFIX_LEN] = prefix
    n = min(len(x), max_len - PREFIX_LEN)
    out[PREFIX_LEN : PREFIX_LEN + n] = x[-n:] if n else x[:0]
    return out


class PretrainingWindows(Dataset):
    """Pretraining windows: "random" starts at a token drawn uniformly over the whole split, so
    long records contribute in proportion; "to_end" takes the last tokens of every record.

    A random start depends only on (seed, epoch, index), so every model draws the same starts.
    """

    def __init__(self, split="train", max_len=512, windows="random", seed=1234):
        _, stoi = load_vocab()
        self.stoi, self.demographics = stoi, _demographics(stoi)
        self.corpus = _Corpus(split)
        self.max_len, self.body_length = max_len, max_len - PREFIX_LEN
        assert windows in ("random", "to_end")
        self.windows = windows
        self.seed, self.epoch = seed, 0
        self.n = (
            max(len(self.corpus), self.corpus.n_tokens // self.body_length)
            if windows == "random"
            else len(self.corpus)
        )

    def set_epoch(self, e):
        self.epoch = int(e)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        corpus = self.corpus
        if self.windows == "random":
            h = hashlib.sha256(f"{self.seed}|{self.epoch}|{i}".encode()).digest()
            p = int.from_bytes(h[:8], "little") % corpus.n_tokens
            j = int(np.searchsorted(corpus.sub_off, p, side="right")) - 1
            lo, hi = int(corpus.sub_off[j]), int(corpus.sub_off[j + 1])
            start = min(p, max(lo, hi - self.body_length))
        else:
            j = i
            lo, hi = int(corpus.sub_off[j]), int(corpus.sub_off[j + 1])
            start = max(lo, hi - self.body_length)
        x = corpus.flat[start : min(start + self.body_length, hi)]
        sid = corpus.subject_id[j]
        t0 = (
            corpus.time_at(j, start - lo, after=_birth(self.demographics, sid)) if hi > lo else None
        )
        out = _pack(_prefix(self.demographics, self.stoi, sid, t0), x, self.max_len)
        return {
            "code": torch.from_numpy(out),
            "mask": torch.from_numpy((out != PAD).astype(np.int64)),
        }


class LabelledAdmissions(Dataset):
    """Labelled admissions: the last tokens strictly before the prediction time, behind a
    prefix whose age is taken at the first token of the window.

    with_events adds what the removal operator needs: where each event starts and when it happened.
    """

    def __init__(self, task: str, split="train", max_len=512, limit=None, with_events=False):
        self.with_events = with_events
        _, stoi = load_vocab()
        self.stoi, self.demographics = stoi, _demographics(stoi)
        labels = pl.read_parquet(paths.LABELS / f"{task}.parquet").filter(pl.col("split") == split)
        if limit:
            labels = labels.head(limit)
        self.corpus = _Corpus(split)
        have = set(self.corpus.subject_id.tolist())
        labels = labels.filter(pl.col("subject_id").is_in(list(have)))
        row_of = {int(s): i for i, s in enumerate(self.corpus.subject_id)}
        self.corpus_rows = np.array(
            [row_of[int(s)] for s in labels["subject_id"].to_list()], dtype=np.int64
        )
        self.prediction_times = np.array(
            labels["prediction_time"].to_list(), dtype="datetime64[us]"
        )
        self.y = labels["label"].to_list()
        self.max_len, self.body_length = max_len, max_len - PREFIX_LEN

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        corpus = self.corpus
        j = int(self.corpus_rows[i])
        n_ev = int(np.searchsorted(corpus.times[j], self.prediction_times[i], side="left"))
        end = int(corpus.sub_off[j] + corpus.ev_off[j][n_ev])
        lo = int(corpus.sub_off[j])
        start = max(lo, end - self.body_length)
        x = corpus.flat[start:end]
        sid = corpus.subject_id[j]
        t0 = (
            corpus.time_at(j, start - lo, after=_birth(self.demographics, sid))
            if end > lo
            else None
        )
        out = _pack(_prefix(self.demographics, self.stoi, sid, t0), x, self.max_len)
        item = {
            "code": torch.from_numpy(out),
            "mask": torch.from_numpy((out != PAD).astype(np.int64)),
            "label": torch.tensor(float(self.y[i])),
            "n_tokens": torch.tensor(len(x)),
        }
        if self.with_events:
            eo = corpus.ev_off[j]
            t = corpus.times[j]
            e0 = int(np.searchsorted(eo, start - lo, side="right")) - 1
            starts = np.maximum(eo[e0:n_ev] - (start - lo), 0).astype(np.int64)
            item["ev_start"] = starts
            item["ev_time_us"] = t[e0:n_ev].astype("datetime64[us]").astype(np.int64)
            item["t_prev_us"] = (
                int(t[e0 - 1].astype("datetime64[us]").astype(np.int64)) if e0 > 0 else -1
            )
        return item
