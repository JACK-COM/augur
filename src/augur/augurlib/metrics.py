"""What a calibration run reports, computed from labelled per-item means: ranking (AUROC with
a bootstrap interval), the cut a target recall needs and what it costs, how far a
probability is from the rate it claims (Brier, ECE, reliability bins), a held-out split
the cut is checked on, and the items two runs disagree on at a cut. No I/O: `calibrate`
prints and stores what these return.
"""
import hashlib
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Probability a random positive outranks a random negative, ties half, by rank sum."""
    if not pos or not neg:
        return float("nan")
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        mid = (i + j + 1) / 2                 # the average rank of a tied run, 1-based
        rank_sum += mid * sum(1 for k in range(i, j) if ranked[k][1])
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def at_cut(pos: Sequence[float], neg: Sequence[float], cut: float) -> Dict[str, float]:
    """Counts and rates when everything at `cut` or above is called positive."""
    tp = sum(1 for v in pos if v >= cut)
    fp = sum(1 for v in neg if v >= cut)
    fn, tn = len(pos) - tp, len(neg) - fp
    return {"cut": cut, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / len(pos) if pos else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan")}


def cut_for_recall(pos: Sequence[float], neg: Sequence[float], recall: float) -> Optional[float]:
    """The highest cut that still calls at least `recall` of the positives positive: the
    fewest false positives that recall allows. None with no positives."""
    if not pos:
        return None
    ranked = sorted(pos, reverse=True)
    # rounded first: 0.28 * 25 is 7.000000000000001 in floats, and ceil would go one deeper
    return ranked[max(0, math.ceil(round(recall * len(ranked), 9)) - 1)]


def brier(probs: Sequence[float], labels: Sequence[bool]) -> float:
    """Mean squared distance between each probability and its 0/1 label. It mixes ranking
    with calibration, so it is read beside the reliability bins, never alone."""
    return sum((p - (1.0 if y else 0.0)) ** 2 for p, y in zip(probs, labels, strict=True)) / len(probs)


def reliability(probs: Sequence[float], labels: Sequence[bool], bins: int = 10) -> List[Dict[str, float]]:
    """Equal-width bins over [0, 1]: each bin's count, mean probability and observed rate."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            out.append({"lo": lo, "hi": hi, "n": len(idx), "mean": sum(probs[i] for i in idx) / len(idx),
                        "rate": sum(1 for i in idx if labels[i]) / len(idx)})
    return out


def ece(bins: Sequence[Dict[str, float]]) -> float:
    """Expected calibration error from `reliability`'s bins: the count-weighted gap between
    each bin's mean probability and its observed rate."""
    n = sum(b["n"] for b in bins)
    return sum(b["n"] * abs(b["mean"] - b["rate"]) for b in bins) / n if n else float("nan")


def bootstrap(pos: Sequence[float], neg: Sequence[float], stat, n: int = 1000,
              seed: int = 0) -> Optional[Tuple[float, float]]:
    """The 95% percentile interval of `stat(pos, neg)` over `n` resamples of each class, seeded
    so a rerun prints the same interval. None when a class is empty or no resample is finite."""
    if not pos or not neg:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        v = stat([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg])
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


def held_out(item_id, fraction: float) -> bool:
    """Whether an item falls in the held-out split: decided by its id's hash, so the split is
    the same on every run and machine, and an item added later never moves another."""
    h = int(hashlib.sha256(str(item_id).encode()).hexdigest()[:8], 16)
    return h / 0x100000000 < fraction


def choice_scores(probs: Sequence[Dict[str, float]], labels: Sequence[str]) -> Dict[str, Any]:
    """For a choice question: accuracy of the most probable option, mean log-loss of the
    labelled option (floored at 1e-6, so a zero costs a bounded penalty), and each labelled
    option's one-vs-rest AUROC."""
    hits = sum(1 for p, y in zip(probs, labels, strict=True) if p and max(p, key=lambda k: p[k]) == y)
    loss = -sum(math.log(max(p.get(y, 0.0), 1e-6)) for p, y in zip(probs, labels, strict=True)) / len(probs)
    per = {}
    for opt in sorted(set(labels)):
        pos = [p.get(opt, 0.0) for p, y in zip(probs, labels, strict=True) if y == opt]
        neg = [p.get(opt, 0.0) for p, y in zip(probs, labels, strict=True) if y != opt]
        per[opt] = auroc(pos, neg)
    return {"accuracy": hits / len(probs), "log_loss": loss, "auroc": per}


def disagreements(a: Dict[str, Any], b: Dict[str, Any], cut: float) -> List[str]:
    """The ids both runs scored that fall on opposite sides of `cut`, sorted."""
    out = []
    for i, x in a.items():
        y: Any = b.get(i)
        if number(x) and number(y) and (x >= cut) != (y >= cut):
            out.append(str(i))
    return sorted(out)


def number(v: Any) -> bool:
    """A real number: an int or float, never a bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def finite(x: Any) -> Any:
    """`x` with every NaN or infinity replaced by None, through dicts, lists and tuples, so
    what is written stays JSON any strict parser reads."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x
