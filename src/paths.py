"""Every location the code reads or writes, from src/conf/data/mimic.yaml.

The roots come from the environment or from a .env file at the repository root (see env.example);
a relative location is taken from the repository root.
"""

from pathlib import Path

from dotenv import load_dotenv

from src import config

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
_locations = config.load("data/mimic")


def _folder(name):
    location = Path(_locations[name])
    return location if location.is_absolute() else ROOT / location


def hosp_table(name):
    """A table of the hosp module of MIMIC-IV, as plain or gzipped CSV, whichever is there."""
    plain = MIMIC_RAW / "hosp" / f"{name}.csv"
    return plain if plain.exists() else plain.with_name(f"{name}.csv.gz")


MIMIC_RAW = _folder("raw_dir")
DATA_ROOT = _folder("data_root")
CORPUS = _folder("tokenized_dir")
LABELS = _folder("labels_dir")
CHECKPOINTS = _folder("checkpoints_dir")
SWEEPS = _folder("sweeps_dir")

PREDICTIONS = _folder("predictions_dir")
SAMPLE = PREDICTIONS / "sample"
COUNT_MODEL = PREDICTIONS / "count_model"
COUNT_MODEL_REMOVAL = PREDICTIONS / "count_model_removal"
PAIRED = PREDICTIONS / "paired"
REFILLED = PREDICTIONS / "refilled"
WINDOW_LENGTH = PREDICTIONS / "window_length"
PREFIX_TEST = PREDICTIONS / "prefix_test"

RESULTS = _folder("results_dir")
FIGURES = RESULTS / "figures"
