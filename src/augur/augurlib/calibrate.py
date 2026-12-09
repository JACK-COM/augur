"""Measuring a backend on a labelled item set: per-question ranking, the cut a target recall
needs and what it costs, calibration error and per-item means, the run that earns a threshold.

`measure` asks and `report` prints. With an output directory, each answer is appended to
`results-<backend>.jsonl` as it lands, so an interrupted run keeps what it paid for and
`resume` asks only what is missing; the means are derived from that journal. An item that
fails is asked once more at the end, and the failures that remain are named, since an AUROC
over the survivors is biased when failures follow length or difficulty. `write` stores each
cut in `thresholds`, bound to the backend, model and question that earned it.
"""
import json
import os
import statistics as st
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import _guard as guard

from . import backends
from . import client
from . import errors
from . import manifest
from . import metrics
from . import thresholds

_number = metrics.number

SHOWN = 20             # disagreeing ids printed; the summary file holds them all


def check_spec(spec: Any) -> dict:
    """An items file Augur can run, or ValueError naming the first fault, before a call is paid for."""
    if not isinstance(spec, dict):
        raise ValueError("an items file is a JSON object with `questions` and `items`")
    from . import request
    request.questions_ok(spec.get("questions"))
    qs = spec["questions"]
    items = spec.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("`items` must be a non-empty list")
    for i, it in enumerate(items):
        if not (isinstance(it, dict) and isinstance(it.get("id"), (str, int)) and "text" in it
                and isinstance(it.get("labels", {}), dict)):
            raise ValueError(f"item {i}: each item needs an `id`, a `text` and an object of `labels`")
        sib = it.get("siblings")
        if it.get("subject") is not None and not isinstance(it["subject"], str):
            raise ValueError(f"item {i}: `subject` must be a string")
        if sib is not None and not (isinstance(sib, list) and all(isinstance(x, str) for x in sib)):
            raise ValueError(f"item {i}: `siblings` must be a list of strings")
        for q, v in it.get("labels", {}).items():
            if q not in qs or v is None:
                continue
            if qs[q].get("type") == "choice":
                if not (isinstance(v, str) and v in (qs[q].get("criteria") or {})):
                    raise ValueError(f"item {i}: label {guard.relay(q, 60)!r} must name one of the question's options")
            elif not isinstance(v, bool):
                raise ValueError(f"item {i}: label {guard.relay(q, 60)!r} must be true, false or null")
    return spec


def fingerprint(it: dict, qs: dict) -> str:
    """What a journal row answered: the item's text and the questions asked, so a resume over
    an edited file or another --questions asks again instead of reusing a stale answer."""
    import hashlib
    return hashlib.sha256(json.dumps([it.get("text"), it.get("subject"), it.get("siblings"), qs],
                                     sort_keys=True, default=str).encode()).hexdigest()[:16]


def headline(answer: dict) -> Optional[float]:
    """The one number an answer gives a threshold: a noul's probability, else a score's
    position, else a choice's confidence."""
    v = answer.get("noul") if answer.get("type") == "noul" else answer.get("score", answer.get("confidence"))
    return float(v) if isinstance(v, (int, float)) else None


def value(answer: dict, qtype: Optional[str]) -> Any:
    """What a run keeps of an answer: a choice's probability per option, else its headline."""
    if qtype == "choice":
        dist = answer.get("probabilities")
        if isinstance(dist, dict) and dist and all(_number(p) for p in dist.values()):
            return {k: float(p) for k, p in dist.items()}
        return None
    return headline(answer)


def _kept(v: Any, qtype: Optional[str]) -> bool:
    """A journal value `value` writes for this type: a distribution for a choice, else a
    number. A 0.8 journal held a choice's confidence as a number; that row is asked again."""
    if qtype == "choice":
        return isinstance(v, dict) and bool(v) and all(_number(p) for p in v.values())
    return _number(v)


def _mean(vals: list) -> Any:
    """The mean of a question's runs: of the numbers, or per option of the distributions."""
    if not vals:
        return None
    if isinstance(vals[0], dict):
        keys = sorted({k for v in vals for k in v})
        return {k: st.mean(v.get(k, 0.0) for v in vals) for k in keys}
    return st.mean(vals)


def lengths(items: List[dict]) -> Dict[str, int]:
    """The shape of the texts calibrated on, so a later caller asking much longer or shorter
    texts is told the threshold may not transfer."""
    n = sorted(len(it["text"] if isinstance(it["text"], str) else json.dumps(it["text"])) for it in items)
    return {"p10": n[len(n) // 10], "median": n[len(n) // 2], "p90": n[min(len(n) - 1, len(n) * 9 // 10)]} if n else {}


def workers_for(cfg: dict, t: str, asked: Optional[int]) -> int:
    """Parallel calls: the type's ceiling first (one laya worker, one device), then what the
    caller asked, then the entry's `workers`, then the type's own pool (one for a server on
    this machine, which queues, so more only add wait inside each call's timeout)."""
    ceiling = backends.TYPES[t].workers
    n = asked or cfg.get("workers") or backends.TYPES[t].pool(cfg)
    return min(n, ceiling) if ceiling else n


def measure(spec: dict, name: str, qs: dict, items: List[dict], runs: int, workers: int, caller: str,
            journal: Optional[Path] = None, resume: bool = False,
            models: Optional[Set[str]] = None) -> Tuple[dict, List[int], List[str]]:
    """Ask each item `runs` times. -> (scores {id: {q: [values]}}, tokens per call, failures).
    `models` collects the model each new answer names."""
    scores: dict = {it["id"]: {q: [] for q in qs} for it in items}
    tokens: List[int] = []
    done: Dict[str, int] = {}
    lock = threading.Lock()
    prints = {it["id"]: fingerprint(it, qs) for it in items}
    if journal and resume and journal.exists():
        text = journal.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            with open(journal, "a", encoding="utf-8") as f:
                f.write("\n")                # the interrupted row's tail, so the next row starts clean
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue                      # a line cut short by the interruption
            if not (isinstance(row, dict) and isinstance(row.get("id"), (str, int)) and isinstance(row.get("values"), dict)):
                continue                      # not a row this journal writes
            if row["id"] in scores and row.get("fp") == prints[row["id"]]:
                done[row["id"]] = done.get(row["id"], 0) + 1
                tokens.append(row["tokens"] if isinstance(row.get("tokens"), int) and row["tokens"] >= 0 else 0)
                if models is not None and isinstance(row.get("model"), str):
                    models.add(row["model"])
                for q, v in row["values"].items():
                    if q in scores[row["id"]] and _kept(v, qs[q].get("type")):
                        scores[row["id"]][q].append(v if isinstance(v, dict) else float(v))
    todo = [it for it in items for _ in range(max(0, runs - done.get(it["id"], 0)))]
    out = open(journal, "a", encoding="utf-8") if journal else None

    def one(it: dict) -> Optional[str]:
        try:
            r = client.ask(it["text"], qs, subject=it.get("subject"), siblings=it.get("siblings"), backend=name,
                           caller=caller)
        except (errors.AugurUnavailable, ValueError, OSError) as e:
            return f"{it['id']}: {e}"
        values = {q: value(r["answers"].get(q) or {}, qs[q].get("type")) for q in qs}
        with lock:
            tokens.append(r["usage"]["input_tokens"])
            if models is not None:
                models.add(r["model"])
            for q, v in values.items():
                if v is not None:
                    scores[it["id"]][q].append(v)
            if out:
                out.write(json.dumps({"id": it["id"], "fp": prints[it["id"]], "values": values,
                                      "tokens": r["usage"]["input_tokens"], "model": r["model"]}) + "\n")
                out.flush()
        return None

    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        failed_items = [it for it, e in zip(todo, ex.map(one, todo), strict=True) if e]
        failures = [e for e in ex.map(one, failed_items) if e]           # each failure asked once more
    except KeyboardInterrupt:
        ex.shutdown(wait=True, cancel_futures=True)  # stop paying: the queued calls never start
        raise
    finally:
        ex.shutdown(wait=True)
        if out:
            out.close()
    return scores, tokens, failures


def _interval(ci: Optional[Tuple[float, float]]) -> str:
    return f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""


def _rates(r: dict) -> str:
    return (f"precision {r['precision']:.3f} recall {r['recall']:.3f}  FP {r['fp']} of {r['fp'] + r['tn']}"
            f"  FN {r['fn']} of {r['fn'] + r['tp']}")


def _binary(q: str, qtype: Optional[str], items: List[dict], means: dict, recall: float, holdout: Optional[float],
            log: Callable[[str], Any], fixed: Optional[float] = None) -> Tuple[dict, Optional[dict]]:
    """A true-or-false question's ranking, cut and calibration. -> (summary, the record --write stores or None)."""
    labelled = [(it["id"], means[it["id"]][q], it["labels"][q]) for it in items
                if isinstance(it["labels"].get(q), bool) and _number(means[it["id"]][q])]
    pos = [v for _, v, y in labelled if y]
    neg = [v for _, v, y in labelled if not y]
    summary: dict = {}
    if not (pos and neg):
        return summary, None
    auc = metrics.auroc(pos, neg)
    ci = metrics.bootstrap(pos, neg, metrics.auroc)
    log(f"  AUROC {auc:.3f}{_interval(ci)}   positives n={len(pos)} min {min(pos):.2f} mean {st.mean(pos):.2f}"
        f"   negatives n={len(neg)} max {max(neg):.2f} mean {st.mean(neg):.2f}")
    summary.update(auroc=auc, auroc_ci=ci)
    fit = [x for x in labelled if not (holdout and metrics.held_out(x[0], holdout))]
    test = [x for x in labelled if holdout and metrics.held_out(x[0], holdout)]
    fpos = [v for _, v, y in fit if y]
    fneg = [v for _, v, y in fit if not y]
    # a cut someone chose (a ruling weighing what each kind of mistake costs) is measured, never moved
    cut = fixed if fixed is not None else metrics.cut_for_recall(fpos, fneg, recall)
    record: Optional[Dict[str, Any]] = None
    if cut is not None and not (fpos and fneg):
        log(f"  no cut: the {'fitting split' if holdout else 'labelled set'} holds no "
            f"{'negatives to cost it' if fpos else 'positives to measure it on'}")
    elif cut is not None:
        on_fit = metrics.at_cut(fpos, fneg, cut)
        cut_ci = None if fixed is not None else metrics.bootstrap(
            fpos, fneg, lambda p, n: metrics.cut_for_recall(p, n, recall))
        log(f"  cut {cut:.3f}{_interval(cut_ci)} {'as given' if fixed is not None else f'for recall >= {recall:g}'}"
            f"{' on the fitting split' if holdout else ''}: {_rates(on_fit)}")
        summary.update(cut=cut, cut_ci=cut_ci, at_cut=on_fit)
        # the figures the cut was chosen on: with a holdout, the fitting split only
        record = {"threshold": round(cut, 6), **({"chosen": "given"} if fixed is not None else {"recall_target": recall}),
                  "recall": round(on_fit["recall"], 6), "precision": metrics.finite(round(on_fit["precision"], 6)),
                  "auroc": round(metrics.auroc(fpos, fneg), 6), "n_positive": len(fpos), "n_negative": len(fneg)}
        if holdout:
            tpos = [v for _, v, y in test if y]
            tneg = [v for _, v, y in test if not y]
            if tpos and tneg:
                held = metrics.at_cut(tpos, tneg, cut)
                log(f"  held out ({len(test)} items, {holdout:g} of the labelled): {_rates(held)}")
                summary["held_out"] = held
                record.update(held_out_recall=round(held["recall"], 6),
                              held_out_precision=round(held["precision"], 6) if held["precision"] == held["precision"] else None)
            else:
                log(f"  held out: {len(test)} items, too few of one class to check the cut on; record withheld")
                record = None
    if qtype == "noul":
        probs = [v for _, v, _ in labelled]
        ys = [y for _, _, y in labelled]
        bins = metrics.reliability(probs, ys)
        b, e = metrics.brier(probs, ys), metrics.ece(bins)
        log(f"  Brier {b:.3f}  ECE {e:.3f} over {len(bins)} reliability bins"
            f"{' (in the summary file)' if bins else ''}; read beside the bins, never alone")
        summary.update(brier=b, ece=e, reliability=bins)
    return summary, record


def _choice(q: str, items: List[dict], means: dict, log: Callable[[str], Any]) -> dict:
    """A choice question's accuracy, log-loss and per-option AUROC on its labelled items."""
    labelled = [(means[it["id"]][q], it["labels"][q]) for it in items
                if isinstance(it["labels"].get(q), str) and isinstance(means[it["id"]][q], dict)]
    if not labelled:
        return {}
    got = metrics.choice_scores([p for p, _ in labelled], [y for _, y in labelled])
    per = "  ".join(f"{guard.relay(k, 30)} {v:.3f}" for k, v in got["auroc"].items() if v == v)  # NaN: one class
    log(f"  accuracy {got['accuracy']:.3f}  log-loss {got['log_loss']:.3f}  n={len(labelled)}"
        f"{'   one-vs-rest AUROC: ' + per if per else ''}")
    return got


def _diff(a: Any, b: Any) -> Optional[float]:
    """How far an item moved between runs: the difference of two numbers, or the largest
    per-option difference of two distributions. None when the two are not comparable."""
    if _number(a) and _number(b):
        return abs(a - b)
    if isinstance(a, dict) and isinstance(b, dict) and all(_number(v) for v in (*a.values(), *b.values())):
        return max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in {*a, *b}), default=None)
    return None


def report(spec: dict, name: str, cfg: dict, qs: dict, items: List[dict], runs: int, scores: dict,
           tokens: List[int], failures: List[str], elapsed: float, compare: Optional[str],
           log: Callable[[str], Any], previous: Optional[dict] = None, recall: float = 0.95,
           holdout: Optional[float] = None, disagree: Optional[float] = None,
           found: Optional[dict] = None, summary: Optional[dict] = None, cut: Optional[float] = None) -> dict:
    """Print the run per question. Returns the per-item means; fills `found` with each
    question's threshold record and `summary` with every figure printed and the bins."""
    means = {id_: {q: _mean(v) for q, v in d.items()} for id_, d in scores.items()}
    found = {} if found is None else found
    summary = {} if summary is None else summary
    log(f"{guard.relay(spec.get('name', 'calibration'), 80)} on backend {name}: {len(items)} items x {runs} run(s), "
        f"{len(qs)} question(s), {sum(tokens):,} input tokens, ${sum(tokens) * float(cfg.get('price_per_mtok') or 0) / 1e6:.4f}, "
        f"{elapsed:.0f}s{', ' + str(len(failures)) + ' errors' if failures else ''}")
    for e in failures[:5]:
        log("  error " + guard.relay(e, 300))
    if failures:
        log(f"  {len(failures)} item(s) unanswered after a second try; the figures below leave them out")
    shape = lengths(items)
    if shape:
        log(f"  texts: median {shape['median']} chars, p10 {shape['p10']}, p90 {shape['p90']}; "
            f"a threshold measured here may not hold for texts far outside that range")
    classes = sorted({str(it.get("class", "?")) for it in items})
    prev = previous if isinstance(previous, dict) else None
    for q in qs:
        log(f"\n[{guard.relay(q, 60)}]")
        qtype = qs[q].get("type")
        if qtype == "choice":
            summary[q] = _choice(q, items, means, log)
        else:
            summary[q], rec = _binary(q, qtype, items, means, recall, holdout, log, cut)
            if rec:
                found[q] = rec
        for c in classes if qtype != "choice" else ():
            v: list = [means[it["id"]][q] for it in items if str(it.get("class", "?")) == c and _number(means[it["id"]][q])]
            if v:
                v.sort()
                log(f"  {guard.relay(c, 10):10s} n={len(v):3d}  mean {st.mean(v):.2f}  min {v[0]:.2f}  med {v[len(v) // 2]:.2f}  max {v[-1]:.2f}")
        if runs > 1 and qtype != "choice":
            sds = [st.pstdev(scores[it["id"]][q]) for it in items if len(scores[it["id"]][q]) > 1]
            if sds:
                log(f"  run-to-run sd: mean {st.mean(sds):.3f}  max {max(sds):.3f}  n>0.05 {sum(1 for s in sds if s > 0.05)}")
        if prev is not None:
            # a means file read back from JSON keys every id as a string
            mine = {str(i): means[i][q] for i in means}
            theirs = {str(i): d.get(q) for i, d in prev.items() if isinstance(d, dict)}
            d = [x for i in mine if (x := _diff(mine[i], theirs.get(i))) is not None]
            if d:
                log(f"  vs {guard.relay(Path(compare).name if compare else 'the previous run', 80)}: mean |diff| "
                    f"{st.mean(d):.3f}  max {max(d):.2f}  n={len(d)}{' (per option, largest)' if qtype == 'choice' else ''}")
            if disagree is not None and qtype != "choice":
                ids = metrics.disagreements(mine, theirs, disagree)
                shown = ", ".join(guard.relay(i, 40) for i in ids[:SHOWN])
                log(f"  disagree at {disagree:g}: {len(ids)} of {len(d)}"
                    f"{': ' + shown if ids else ''}{f' and {len(ids) - SHOWN} more' if len(ids) > SHOWN else ''}")
                summary[q]["disagree"] = {"cut": disagree, "ids": ids}
    return means


def calibrate(spec: dict, *, backend: Optional[str] = None, runs: int = 1, limit: Optional[int] = None,
              questions: Optional[List[str]] = None, workers: Optional[int] = None, out_dir: Optional[str] = None,
              compare: Optional[str] = None, resume: bool = False, caller: str = "calibrate",
              log: Callable[[str], Any] = print, previous: Optional[dict] = None, recall: float = 0.95,
              holdout: Optional[float] = None, disagree: Optional[float] = None, write: bool = False,
              cut: Optional[float] = None) -> dict:
    """Ask every item in isolation, `runs` times, and report per question. Returns the per-item means.
    `recall` picks each cut, chosen on the items `holdout` leaves in and checked on the rest;
    `cut` fixes the cut instead, measured as given; `disagree` lists the items this run and
    `compare`'s fall either side of; `write` stores each cut."""
    check_spec(spec)
    if not 0 < recall <= 1:
        raise ValueError("--recall takes a fraction above 0 and at most 1")
    if cut is not None and not 0 < cut <= 1:
        raise ValueError("--cut takes a probability above 0 and at most 1")
    if holdout is not None and not 0 < holdout < 1:
        raise ValueError("--holdout takes a fraction above 0 and below 1")
    if disagree is not None and not (compare or previous is not None):
        raise ValueError("--disagree compares against a prior run; name it with --compare")
    if compare and previous is None:
        from . import request
        previous = request.load(compare, "--compare")
    name, cfg, t = manifest.backend_entry(backend)
    qs = {k: v for k, v in spec["questions"].items() if not questions or k in questions}
    unknown = sorted(set(questions or []) - set(spec["questions"]))
    if unknown:
        raise ValueError(f"no question named {', '.join(map(repr, unknown))}; the file has {guard.relay(', '.join(spec['questions']), 300)}")
    items = spec["items"][:limit] if limit else spec["items"]
    journal = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        journal = Path(out_dir) / f"results-{name}.jsonl"
        if journal.exists() and not resume:
            journal.unlink()                  # a fresh run starts a fresh journal; --resume keeps it
    t0 = time.time()
    models: Set[str] = set()
    scores, tokens, failures = measure(spec, name, qs, items, runs, workers_for(cfg, t, workers), caller,
                                       journal, resume, models)
    found: dict = {}
    summary: dict = {}
    means = report(spec, name, cfg, qs, items, runs, scores, tokens, failures, time.time() - t0, compare, log,
                   previous, recall, holdout, disagree, found, summary, cut)
    if out_dir:
        with open(Path(out_dir) / f"means-{name}.json", "w", encoding="utf-8") as f:
            json.dump(means, f, indent=1)
        with open(Path(out_dir) / f"shape-{name}.json", "w", encoding="utf-8") as f:
            json.dump(lengths(items), f)
        with open(Path(out_dir) / f"summary-{name}.json", "w", encoding="utf-8") as f:
            json.dump(metrics.finite({"backend": name, "models": sorted(models), "recall": recall,
                                      "holdout": holdout, "questions": summary}), f, indent=1, allow_nan=False)
        log(f"\nper-item means: {Path(out_dir) / f'means-{name}.json'}")
    if write:
        if len(models) != 1:
            log(f"\nnothing written: a threshold binds to one model, and this run answered with "
                f"{len(models) or 'no'} model{'s' if len(models) != 1 else ''}")
        elif not found:
            log("\nnothing written: no question had both classes labelled"
                f"{' on both splits' if holdout else ''}")
        else:
            model = next(iter(models))
            done = thresholds.record(name, model, {q: qs[q] for q in found}, found,
                                     guard.relay(spec.get("name", "calibration"), 80))
            log(f"\nthresholds for {name} {guard.relay(model, 60)} written to {thresholds.path()}: {', '.join(done)}")
    return means
