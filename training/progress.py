"""Live progress for the training and evaluation stages of ETB_LLM_Categoriser.ipynb (v1.5.0).

``parse_line`` reads one line of mlx-lm or evaluate.py output, ``ProgressTracker`` turns the
lines into a one-line bar with an ETA, and ``StageProgress`` redraws that line in place in the
notebook. Nothing here trains or loads a model.

mlx-lm draws its own live bar when FORCE_COLOR is set, which Jupyter kernels do. Through a
pipe each redraw becomes a new line, several a second, so those frames are read for the
step count and not printed.
"""
import html
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass

WARMUP_STEPS = 10          # the first steps include compilation, so they are left out of the rate
BAR_WIDTH = 20

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_NUM = r"([0-9.]+(?:e[+-]?\d+)?|nan|inf)"
_BAR = re.compile(r"^\s*(train|val)\s+[█▏▎▍▌▋▊▉░]+\s+\d+%\s*·\s*([\d,]+)/([\d,]+)\s*$")
_TRAIN_ROW = re.compile(rf"^\s*(\d[\d,]*)\s+{_NUM}\s*[▲▼]?\s+([\d,.]+)\s+[\d,.]+k?\s*$")
_VAL_ROW = re.compile(rf"^\s*(\d[\d,]*)\s+val\s+{_NUM}\b")
_TRAIN_CLASSIC = re.compile(rf"^\s*Iter (\d+): Train loss {_NUM}")
_VAL_CLASSIC = re.compile(rf"^\s*Iter (\d+): Val loss {_NUM}")
_TOKENS_CLASSIC = re.compile(r"Tokens/sec ([0-9.]+)")
_GENERATED = re.compile(r"^\s*generated (\d+)/(\d+)\s*$")
_SAVE = re.compile(r"^\s*(?:save\s+\S+\.safetensors|Iter \d+: Saved adapter weights\b.*)\s*$")
# "Early-Warning" is a category name, not a warning.
_IMPORTANT = re.compile(r"error|(?<!early-)warning|exception|traceback|failed|killed|out of memory"
                        r"|^Best checkpoint|^No validation losses", re.I)
_TABLE_HEAD = re.compile(r"^\s*iter\s+train_loss\s+tok/s\s+tokens\s*$")


@dataclass
class Update:
    """What one line says. ``kind``: train, val, bar, val_bar, eval, or noise (nothing to show)."""
    kind: str
    step: int | None = None
    total: int | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    tokens_per_second: float | None = None


def clean(line):
    return _ANSI.sub("", line).rstrip()


def split_lines(text):
    """Split on ``\\r`` as well as ``\\n``; a redrawn line is a new line."""
    return re.split(r"\r\n|\r|\n", text.removesuffix("\n"))


def _int(value):
    return int(value.replace(",", ""))


def parse_line(line):
    """``Update`` for a progress line, or None for any other text."""
    line = clean(line)
    if match := _BAR.match(line):
        kind = "bar" if match[1] == "train" else "val_bar"
        return Update(kind, _int(match[2]), _int(match[3]))
    if match := _VAL_ROW.match(line) or _VAL_CLASSIC.match(line):
        return Update("val", _int(match[1]), val_loss=float(match[2]))
    if match := _TRAIN_CLASSIC.match(line):
        tokens = _TOKENS_CLASSIC.search(line)
        return Update("train", _int(match[1]), train_loss=float(match[2]),
                      tokens_per_second=float(tokens[1]) if tokens else None)
    if match := _TRAIN_ROW.match(line):
        return Update("train", _int(match[1]), train_loss=float(match[2]),
                      tokens_per_second=float(match[3].replace(",", "")))
    if match := _GENERATED.match(line):
        return Update("eval", int(match[1]), int(match[2]))
    if _SAVE.match(line) or _TABLE_HEAD.match(line):
        return Update("noise")
    return None


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, minutes = seconds // 3600, seconds % 3600 // 60
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{seconds % 60:02d}s" if minutes else f"{seconds}s"


class ProgressTracker:
    """Progress of one stage of one model. ``unit`` is "step" (training) or "row" (evaluation)."""

    def __init__(self, label, total, unit="step", clock=time.monotonic):
        self.label, self.total, self.unit, self.clock = label, total, unit, clock
        self.started = clock()
        self.step = 0
        self.train_loss = self.val_loss = self.best_loss = self.best_step = None
        self.tokens_per_second = None
        self.state = "running"
        self._anchor = None            # (step, time) the rate is measured from
        self._last = (0, self.started)
        self._ended = None

    def apply(self, update):
        if update.kind in ("noise", "val_bar"):
            return
        if update.total:
            self.total = update.total
        if update.train_loss is not None:
            self.train_loss = update.train_loss
        if update.tokens_per_second is not None:
            self.tokens_per_second = update.tokens_per_second
        if update.val_loss is not None:
            self.val_loss = update.val_loss
            if update.val_loss == update.val_loss and (       # skip nan
                    self.best_loss is None or update.val_loss < self.best_loss):
                self.best_loss, self.best_step = update.val_loss, update.step
            return                     # validation runs before its step is trained
        if update.step > self.step:
            self.step = update.step
            self._last = (self.step, self.clock())
            if self._anchor is None and self.step >= WARMUP_STEPS:
                self._anchor = self._last

    def finish(self, ok=True):
        self._ended = self.clock()
        self.state = "done" if ok else "stopped"
        if ok:
            self.step = self.total

    @property
    def elapsed(self):
        return (self.clock() if self._ended is None else self._ended) - self.started

    @property
    def seconds_per_step(self):
        """Wall-clock seconds per step, validation included; None until it can be measured."""
        step, when = self._last
        if self._anchor and step > self._anchor[0]:
            return (when - self._anchor[1]) / (step - self._anchor[0])
        if self.unit == "row" and step:            # rows arrive in batches of 25
            return (when - self.started) / step
        return None

    @property
    def eta(self):
        rate = self.seconds_per_step
        return None if rate is None else rate * max(0, self.total - self.step)

    @property
    def fraction(self):
        return min(1.0, self.step / self.total) if self.total else 0.0

    def details(self):
        parts = [f"{self.step:,} / {self.total:,}{' rows' if self.unit == 'row' else ''} "
                 f"({int(100 * self.fraction)}%)"]
        if self.train_loss is not None:
            parts.append(f"loss {self.train_loss:.3f}")
        if self.val_loss is not None:
            best = "" if self.best_loss is None else f" (best {self.best_loss:.3f} @ {self.best_step:,})"
            parts.append(f"val {self.val_loss:.3f}{best}")
        rate = self.seconds_per_step
        if rate is not None:
            parts.append(f"{rate:.1f} s/{self.unit}")
        parts.append(f"elapsed {format_duration(self.elapsed)}")
        if self.state != "running":
            parts.append(self.state)
        else:
            parts.append("ETA " + ("--" if self.eta is None else format_duration(self.eta)))
        return " · ".join(parts)

    def bar(self):
        filled = int(self.fraction * BAR_WIDTH)
        return f"▕{'█' * filled}{'░' * (BAR_WIDTH - filled)}▏"

    def text(self):
        return f"{self.label} {self.bar()} {self.details()}"


class StageProgress:
    """Shows a tracker while a stage runs, and decides which of its lines are printed.

    In a notebook the bar is one line that redraws in place, at most once per ``interval``
    seconds. Elsewhere it is printed at every 5%. Besides the bar only errors, warnings and
    the choice of checkpoint are printed. If the stage fails, its last hidden lines are too.
    """

    def __init__(self, label, total, unit="step", interval=1.0, clock=time.monotonic):
        self.tracker = ProgressTracker(label, total, unit, clock)
        self.interval, self.clock = interval, clock
        self._drawn = clock()
        self._printed = 0
        self._in_traceback = False
        self._hidden = deque(maxlen=20)
        self._display_id = None
        self._publish = _notebook_display()
        if self._publish:
            self._display_id = uuid.uuid4().hex
            self._draw(first=True)

    def feed(self, line):
        """Handle one line of stage output."""
        for part in split_lines(line):
            update = parse_line(part)
            text = clean(part)
            if update:
                self.tracker.apply(update)
                self._refresh()
            elif text:
                self._in_traceback |= text.startswith("Traceback")
                if self._in_traceback or _IMPORTANT.search(text):
                    print(text, flush=True)
                else:
                    self._hidden.append(text)

    def finish(self, ok=True):
        self.tracker.finish(ok)
        self._draw()
        if not ok and self._hidden:
            print("Last other output:", *self._hidden, sep="\n", flush=True)

    def _refresh(self):
        if self._publish:
            if self.clock() - self._drawn >= self.interval:
                self._draw()
        elif int(self.tracker.fraction * 20) > self._printed:
            self._printed = int(self.tracker.fraction * 20)
            self._draw()

    def _draw(self, first=False):
        self._drawn = self.clock()
        text = self.tracker.text()
        if not self._publish:
            print(text, flush=True)
            return
        data = {"text/plain": text, "text/html": self._html()}
        self._publish(data, raw=True, display_id=self._display_id, update=not first)

    def _html(self):
        color = {"running": "#4682B4", "done": "#3C8D5A", "stopped": "#FA5F55"}[self.tracker.state]
        label, bar, details = map(html.escape, (self.tracker.label, self.tracker.bar(), self.tracker.details()))
        return ('<div style="font-family:monospace;white-space:nowrap;overflow-x:auto">'
                f'<b>{label}</b> <span style="color:{color}">{bar}</span> {details}</div>')


def _notebook_display():
    """IPython's ``display`` when a kernel can update outputs in place, else None."""
    try:
        from IPython import get_ipython
        from IPython.display import display
    except ImportError:
        return None
    shell = get_ipython()
    return display if getattr(shell, "kernel", None) is not None else None
