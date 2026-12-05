"""Pinned sources, five-scene scope and benchmark settings."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
CACHE = Path(os.environ.get("CV_PROJECT_CACHE", Path.home() / ".cache/cv-project4"))
ASSETS = CACHE / "hibs-part3"
UPSTREAM = ASSETS / "upstream/hibs"
BACKBONE = CACHE / "upstream/i3dgs"
HIBS_COMMIT = "45c4b728173b83e8610cee1901a49e66b36aa411"
I3DGS_COMMIT = "cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42"
PPISP_COMMIT = "a247368047651db2e03e6f97a36e4f5bebbe5c5f"

# Changes here start a new numbered experiment, never overwrite an existing run.
EXPERIMENT = {
    "seed": 42,
    "preset": "frozen-tuned-i3dgs-with-official-HIBS-components",
    "evaluation_split": "test",
    "save_all_renders": True,
    "plotting": True,
    "test_appearance": "training-neighbour-mean-PPISP",
    "test_time_optimization": False,
}
