"""Features of the count model, taken from the whole history before the prediction time:
S, 16 demographic features, and R, 30 record-count features (log counts of tokens, events and kinds
of token, time span and recency). The death tokens MEDS_DEATH and HOSPITAL_DISCHARGE//DIED are
left out of every token count.
"""

from dataclasses import dataclass

import numpy as np

from src.experiments import sample, task_data
from src.missingness import removal
from src.data import dataset as source

TOKEN_KINDS = (
    "LAB MEDICATION INGREDIENT_START INGREDIENT_END DIAGNOSIS OUTPUT MICRO INFUSION_START "
    "INFUSION_END PROCEDURE EMAR PHARMACY TRANSFER_TO HOSPITAL_ADMISSION HOSPITAL_DISCHARGE "
    "ORDER DATETIME OMR SERVICE HCPCS ICU TIME"
).split()
CATEGORIES = tuple(kind for kind in TOKEN_KINDS if kind not in ("LAB", "HOSPITAL_DISCHARGE")) + (
    "LAB_WITHOUT_VALUE",
    "LAB_MIDDLE_DECILES",
    "LAB_EXTREME_DECILES",
    "HOSPITAL_DISCHARGE",
    "HOSPITAL_DISCHARGE//DIED",
    "MEDS_BIRTH",
    "MEDS_DEATH",
    "OTHER",
)
INDEX = {category: i for i, category in enumerate(CATEGORIES)}
N_CATEGORIES = len(CATEGORIES)
DEATH_TOKENS = ("HOSPITAL_DISCHARGE//DIED", "MEDS_DEATH")
COUNTED = [INDEX[c] for c in CATEGORIES if c not in DEATH_TOKENS + ("OTHER",)]
WINDOW_BODY = 507

DEMOGRAPHIC_FEATURES = (
    [f"gender_{g}" for g in source.GENDERS]
    + [f"race_{r}" for r in source.RACES]
    + [f"marital_{m}" for m in source.MARITALS]
    + ["age_pred", "age_missing"]
)
COUNTED_KINDS = [kind for kind in TOKEN_KINDS if kind != "HOSPITAL_ADMISSION"]
RECORD_FEATURES = (
    ["log_n_tokens", "log_n_events", "log_n_tokens_window"]
    + [f"log_cnt_{kind}" for kind in COUNTED_KINDS]
    + [
        "log_n_hosp_admissions",
        "log_cur_visit_tokens",
        "log_span_days",
        "log_hours_since_last_event",
        "lab_extreme_share",
        "has_birth",
    ]
)
FEATURE_NAMES = {
    "S": DEMOGRAPHIC_FEATURES,
    "R": RECORD_FEATURES,
    "SR": DEMOGRAPHIC_FEATURES + RECORD_FEATURES,
}
AGE_COLUMN = DEMOGRAPHIC_FEATURES.index("age_pred")
FIRST_COLUMN = {"gender": 0, "race": 3, "marital": 9}


class Vocabulary:
    """Per token id: count category, whether it is structural, and demographic field and level."""

    def __init__(self):
        self.itos, self.stoi = source.load_vocab()
        decile, self.structural, _ = removal.build_lookups(self.itos)
        category = np.full(len(self.itos), INDEX["OTHER"], dtype=np.uint8)
        for i, code in enumerate(self.itos):
            kind = code.split("//")[0]
            if code == "HOSPITAL_DISCHARGE//DIED":
                category[i] = INDEX["HOSPITAL_DISCHARGE//DIED"]
            elif kind == "LAB":
                category[i] = (
                    INDEX["LAB_WITHOUT_VALUE"]
                    if decile[i] < 0
                    else (
                        INDEX["LAB_EXTREME_DECILES"]
                        if decile[i] in (1, 10)
                        else INDEX["LAB_MIDDLE_DECILES"]
                    )
                )
            elif kind in INDEX:
                category[i] = INDEX[kind]
        self.category = category
        uncounted = {
            self.itos[i].split("//")[0] for i in np.flatnonzero(category == INDEX["OTHER"])
        }
        assert uncounted <= {"[PAD]", "[MASK]", "GENDER", "RACE", "MARITAL", "AGE_T1", "AGE_T2"}
        self.demographic_level = {}
        for field, prefix, levels in (
            ("gender", "GENDER", source.GENDERS),
            ("race", "RACE", source.RACES),
            ("marital", "MARITAL", source.MARITALS),
        ):
            for k, level in enumerate(levels):
                self.demographic_level[self.stoi[f"{prefix}//{level}"]] = (field, k)


@dataclass
class SplitFeatures:
    """Features of every labelled admission of a split, and where its history lies in the corpus."""

    dataset: object
    y: np.ndarray
    subject_id: np.ndarray
    S: np.ndarray
    R: np.ndarray
    history_start: np.ndarray
    history_end: np.ndarray
    visit_start: np.ndarray
    n_events: np.ndarray

    def matrix(self, feature_set):
        return matrix(feature_set, self.S, self.R)


def matrix(feature_set, S, R):
    if feature_set == "S":
        return S
    if feature_set == "R":
        return R
    return np.concatenate([S, R], 1)


def record_features(counts, n_events, visit_counts, span_days, hours_since_last_event):
    """The R block, from token counts by category over each history and over its current visit."""
    counts = np.asarray(counts, dtype=np.float64)
    visit_counts = np.asarray(visit_counts, dtype=np.float64)
    n_tokens = counts[:, COUNTED].sum(1)
    count_of_kind = {}
    for kind in COUNTED_KINDS:
        if kind == "LAB":
            count_of_kind[kind] = (
                counts[:, INDEX["LAB_WITHOUT_VALUE"]]
                + counts[:, INDEX["LAB_MIDDLE_DECILES"]]
                + counts[:, INDEX["LAB_EXTREME_DECILES"]]
            )
        else:
            count_of_kind[kind] = counts[:, INDEX[kind]]
    with_decile = counts[:, INDEX["LAB_MIDDLE_DECILES"]] + counts[:, INDEX["LAB_EXTREME_DECILES"]]
    extreme_share = np.divide(
        counts[:, INDEX["LAB_EXTREME_DECILES"]],
        with_decile,
        out=np.zeros_like(with_decile),
        where=with_decile > 0,
    )
    columns = [
        np.log1p(n_tokens),
        np.log1p(np.asarray(n_events, float)),
        np.log1p(np.minimum(n_tokens, WINDOW_BODY)),
    ]
    columns += [np.log1p(count_of_kind[kind]) for kind in COUNTED_KINDS]
    columns += [
        np.log1p(counts[:, INDEX["HOSPITAL_ADMISSION"]]),
        np.log1p(visit_counts[:, COUNTED].sum(1)),
        np.log1p(np.maximum(np.asarray(span_days, float), 0.0)),
        np.log1p(np.maximum(np.asarray(hours_since_last_event, float), 0.0)),
        extreme_share,
        (counts[:, INDEX["MEDS_BIRTH"]] > 0).astype(np.float64),
    ]
    R = np.stack(columns, 1)
    assert R.shape[1] == len(RECORD_FEATURES)
    return R


def event_times(ds):
    """Per row: start and end of the history in the corpus, its number of events, and the times of
    its first event after birth and of its last event before the prediction time."""
    corpus = ds.corpus
    n = len(ds)
    start = np.asarray(corpus.sub_off)[ds.corpus_rows].astype(np.int64)
    n_events = np.zeros(n, np.int64)
    end = np.zeros(n, np.int64)
    last = np.zeros(n, "datetime64[us]")
    first = np.zeros(n, "datetime64[us]")
    next_is_later = np.ones(n, bool)
    for r in range(n):
        j = int(ds.corpus_rows[r])
        t = corpus.times[j]
        k = int(np.searchsorted(t, ds.prediction_times[r], side="left"))
        n_events[r] = k
        end[r] = start[r] + int(corpus.ev_off[j][k])
        if k > 0:
            last[r] = t[k - 1]
        if k < len(t):
            next_is_later[r] = t[k] >= ds.prediction_times[r]
        birth = source._birth(ds.demographics, corpus.subject_id[j])
        if len(t):
            if birth is None:
                first[r] = t[0]
            else:
                q = int(np.searchsorted(t, birth, side="right"))
                first[r] = t[q] if q < len(t) else t[0]
    counted = n_events > 0
    assert (
        last[counted] < ds.prediction_times[counted]
    ).all(), "an event at the prediction time is counted"
    assert next_is_later.all(), "an event before the prediction time is not counted"
    return start, end, n_events, first, last


def category_counts(flat, category, start, end):
    """Token counts by category over each history and over its current visit, which begins after the
    last HOSPITAL_ADMISSION token of the history."""
    token_category = category[flat]
    order = np.argsort(token_category, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(token_category, minlength=N_CATEGORIES))])
    del token_category
    admission = INDEX["HOSPITAL_ADMISSION"]
    admissions = order[bounds[admission] : bounds[admission + 1]]
    k = np.searchsorted(admissions, end, side="left") - 1
    last_admission = np.where(k >= 0, admissions[np.maximum(k, 0)], -1)
    visit_start = np.where(last_admission >= start, last_admission + 1, end)
    counts = np.zeros((len(start), N_CATEGORIES), np.int64)
    visit_counts = np.zeros((len(start), N_CATEGORIES), np.int64)
    for c in range(N_CATEGORIES):
        positions = order[bounds[c] : bounds[c + 1]]
        if positions.size == 0:
            continue
        before_end = np.searchsorted(positions, end)
        counts[:, c] = before_end - np.searchsorted(positions, start)
        visit_counts[:, c] = before_end - np.searchsorted(positions, visit_start)
    assert (counts[:, INDEX["OTHER"]] == 0).all(), "padding or demographic tokens inside a history"
    assert np.array_equal(counts.sum(1), end - start)
    return counts, visit_counts, visit_start


def demographic_features(ds, subject_id, vocabulary):
    """The S block: one-hot gender, race and marital status, age at the prediction time, and a flag
    for an unknown birth year."""
    stoi = vocabulary.stoi
    unknown = (stoi["GENDER//UNKNOWN"], stoi["RACE//UNKNOWN"], stoi["MARITAL//UNKNOWN"], None)
    n = len(ds)
    S = np.zeros((n, len(DEMOGRAPHIC_FEATURES)))
    birth_year = np.full(n, np.nan)
    for r in range(n):
        demographics = ds.demographics.get(int(subject_id[r]), unknown)
        for field, token in zip(FIRST_COLUMN, demographics[:3]):
            token_field, level = vocabulary.demographic_level[token]
            assert token_field == field
            S[r, FIRST_COLUMN[field] + level] = 1.0
        if demographics[3] is not None:
            birth_year[r] = demographics[3]
    known = ~np.isnan(birth_year)
    january = np.zeros(n, "datetime64[us]")
    years_since_1970 = birth_year[known].astype(np.int64) - 1970
    january[known] = years_since_1970.astype("datetime64[Y]").astype("datetime64[us]")
    years = np.where(
        known, (ds.prediction_times - january) / np.timedelta64(1, "D") / 365.25, np.nan
    )
    S[:, AGE_COLUMN] = np.floor(np.clip(years, 0.0, 99.0))
    S[:, AGE_COLUMN + 1] = (~known).astype(float)
    return S


def assert_history_ends_with_window(ds, flat, start, end, task, split):
    """On 200 random rows the counted history must end with the dataset's 512-token window."""
    rng = np.random.default_rng(sample.seed_int(f"RQ3|tailmatch|{task}|{split}"))
    prefix_len = source.PREFIX_LEN
    for r in sorted(rng.choice(len(ds), min(200, len(ds)), replace=False).tolist()):
        item = ds[r]
        window = item["code"].numpy()
        history = flat[start[r] : end[r]]
        m = min(len(history), WINDOW_BODY)
        same = np.array_equal(history[len(history) - m :], window[prefix_len : prefix_len + m])
        same = same and (window[prefix_len + m :] == 0).all() and m == int(item["n_tokens"])
        assert same, f"{task}/{split} row {r}: the counted history is not the dataset's window"


def split_features(task, split, vocabulary):
    ds = task_data.task_dataset(task, split, 512)
    corpus = ds.corpus
    subject_id = np.asarray(corpus.subject_id)[ds.corpus_rows].astype(np.int64)
    y = np.asarray(ds.y, dtype=np.int8)
    start, end, n_events, first, last = event_times(ds)
    flat = np.asarray(corpus.flat)
    counts, visit_counts, visit_start = category_counts(flat, vocabulary.category, start, end)
    has_events = n_events > 0
    span_days = np.where(has_events, (last - first) / np.timedelta64(1, "D"), 0.0)
    hours = np.where(has_events, (ds.prediction_times - last) / np.timedelta64(1, "h"), 0.0)
    assert_history_ends_with_window(ds, flat, start, end, task, split)
    return SplitFeatures(
        dataset=ds,
        y=y,
        subject_id=subject_id,
        S=demographic_features(ds, subject_id, vocabulary),
        R=record_features(counts, n_events, visit_counts, span_days, hours),
        history_start=start,
        history_end=end,
        visit_start=visit_start,
        n_events=n_events,
    )
