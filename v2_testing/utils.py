"""Small helpers shared across steps."""
import re
import sys
from pathlib import Path

# Import from v2_testing config
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "config"))
from etb_config import CATEGORIES


def add_root_to_path():
    root = str(Path(__file__).resolve().parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def inr(x):
    x = float(x)
    if x == 0:
        return "₹0"
    return f"₹{x / 1e5:.1f}L" if x >= 1e5 else f"₹{round(x / 1000)}k"


def yn(b):
    return "yes" if bool(b) else "no"


def parse_category(text):
    m = re.search(r"Category:\s*(.+)", text)
    c = m.group(1).strip().rstrip(".") if m else ""
    return c if c in CATEGORIES else "INVALID"


def grounded(text, record_text):
    """True if every number cited in the Thoughts also appears in the input record."""
    thoughts = text.split("Category:")[0]
    return all(n in record_text for n in re.findall(r"\d+(?:\.\d+)?", thoughts))