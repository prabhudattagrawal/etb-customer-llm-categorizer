"""Small helpers shared across steps."""
import re
import sys
from pathlib import Path

from config import CATEGORIES, SEGMENTS


def add_root_to_path():
    root = str(Path(__file__).resolve().parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def inr(x):
    x = float(x)
    if x == 0:
        return "₹0"
    return f"₹{x / 1e5:.1f}L" if x >= 1e5 else f"₹{round(x / 1000)}k"


def inr_exact(x):
    """Exact rupee amount with thousands separators, e.g. ₹152,340.

    Used in prompts and Thoughts so the model sees the same number the rules
    compare against. ``inr`` rounds (₹1.5L, ₹10k), which hid which side of a
    rule cutoff a customer was on.
    """
    return f"₹{int(round(float(x))):,}"


def yn(b):
    return "yes" if bool(b) else "no"


def parse_category(text):
    m = re.search(r"Category:\s*(.+)", text)
    c = m.group(1).strip().rstrip(".") if m else ""
    return c if c in CATEGORIES else "INVALID"


def parse_segment(text):
    m = re.search(r"Segment:\s*(.+)", text)
    s = m.group(1).strip().rstrip(".") if m else ""
    return s if s in SEGMENTS else "INVALID"


def parse_risk_flag(text):
    """'yes' / 'no' from a 'Risk flag:' line, else 'INVALID'."""
    m = re.search(r"Risk flag:\s*(yes|no)\b", text, flags=re.IGNORECASE)
    return m.group(1).lower() if m else "INVALID"


def grounded(text, record_text):
    """True if every number cited in the Thoughts also appears in the input record."""
    thoughts = re.split(r"Risk flag:|Segment:|Category:", text)[0]
    return all(n in record_text for n in re.findall(r"\d+(?:\.\d+)?", thoughts))


def eval_sample(frame, n, seed, min_per_class=0, label_col="category"):
    """Sample evaluation rows, keeping at least ``min_per_class`` of every class.

    Each class first contributes ``min(min_per_class, rows available)`` rows, then
    the rest of ``n`` is filled at random from the remaining rows. The result can
    hold more than ``n`` rows when ``min_per_class * classes > n``. With
    ``min_per_class=0`` (the project default) this is a plain random sample: class
    counts follow the test split, accuracy estimates the score on the whole split,
    and small classes have few rows, so their scores are noisy.

    With a floor, small classes are over-represented, so read macro-F1 and
    per-class scores; overall accuracy is then not a population estimate.
    """
    import pandas as pd

    n = min(int(n), len(frame))
    if min_per_class <= 0:
        return frame.sample(n, random_state=seed).copy()
    parts = [group.sample(min(min_per_class, len(group)), random_state=seed)
             for _, group in frame.groupby(label_col, sort=True)]
    picked = pd.concat(parts)
    remaining = frame.drop(index=picked.index)
    extra = max(0, n - len(picked))
    if extra:
        picked = pd.concat([picked, remaining.sample(min(extra, len(remaining)), random_state=seed)])
    return picked.sample(frac=1, random_state=seed).copy()


def risk_segment_metrics(frame, outputs):
    """Scores for the two parts of a v1.5.0 answer; {} for older labelled data.

    Risk flag: precision/recall/F1 of 'yes'. Segment: accuracy and macro-F1.
    INVALID parses count as wrong.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    if "risk_flag" not in frame or "segment" not in frame:
        return {}
    truth_flag = ["yes" if bool(v) else "no" for v in frame["risk_flag"]]
    pred_flag = [parse_risk_flag(o) for o in outputs]
    pred_seg = [parse_segment(o) for o in outputs]
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth_flag, pred_flag, labels=["yes"], average=None, zero_division=0)
    return {
        "risk_precision": float(precision[0]),
        "risk_recall": float(recall[0]),
        "risk_f1": float(f1[0]),
        "risk_invalid": int(sum(p == "INVALID" for p in pred_flag)),
        "segment_accuracy": float(accuracy_score(frame["segment"], pred_seg)),
        "segment_macro_f1": float(f1_score(frame["segment"], pred_seg, labels=SEGMENTS,
                                           average="macro", zero_division=0)),
        "segment_invalid": int(sum(p == "INVALID" for p in pred_seg)),
    }
