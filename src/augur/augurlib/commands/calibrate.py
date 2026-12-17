"""`augur calibrate`: measure a backend on a labelled items file."""
import argparse

from .. import calibrate as measure
from .. import client, errors, request
from .base import Verb, bad_input, count, unavailable


def runs(v: str) -> int:
    """argparse type: one to twenty repeats; each is a billed call per item."""
    n = count(v)
    if n > 20:
        raise argparse.ArgumentTypeError("--runs takes at most 20; each run is a billed call per item")
    return n


def fraction(v: str) -> float:
    """argparse type: a number from 0 to 1; calibrate checks each flag's own bounds."""
    try:
        f = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not a number") from None
    if not 0 <= f <= 1:
        raise argparse.ArgumentTypeError(f"{v!r} is not between 0 and 1")
    return f


def args(c: argparse.ArgumentParser) -> None:
    c.add_argument("items", help="JSON file of questions and labelled items")
    c.add_argument("--runs", type=runs, default=1, metavar="N", help="repeats per item (default 1, at most 20)")
    c.add_argument("--limit", type=int, metavar="N", help="first N items only")
    c.add_argument("--questions", metavar="a,b", help="comma-separated subset of the file's questions")
    c.add_argument("--workers", type=count, metavar="N",
                   help="parallel calls (default: the entry's `workers`, else 1 for a server on this machine, else 6)")
    c.add_argument("--out", metavar="DIR", help="directory for the answers as they land and the per-item means")
    c.add_argument("--resume", action="store_true", help="with --out, ask only what an interrupted run left unasked")
    c.add_argument("--compare", metavar="FILE", help="a prior run's per-item means JSON")
    pick = c.add_mutually_exclusive_group()
    pick.add_argument("--recall", type=fraction, default=0.95, metavar="R",
                      help="the recall each question's cut must keep (default 0.95)")
    pick.add_argument("--cut", type=fraction, metavar="T",
                      help="measure and store this cut instead of choosing one, as when a ruling set it")
    c.add_argument("--holdout", type=fraction, metavar="F",
                   help="choose the cut on the other items and check it on this fraction, split by id")
    c.add_argument("--disagree", type=fraction, metavar="T",
                   help="with --compare, list the items the two runs fall either side of T on")
    c.add_argument("--write", action="store_true",
                   help="store each cut for this backend, model, and question, where `ask` reports it")


def run(a: argparse.Namespace) -> int:
    try:
        spec = measure.check_spec(request.load(a.items, "the items file"))
        prev = request.load(a.compare, "--compare") if a.compare else None
        if a.resume and not a.out:
            raise ValueError("--resume continues the run in --out DIR; name the directory")
    except (OSError, ValueError) as e:
        return bad_input(e)
    ok, reason = client.available(a.backend)
    if not ok:
        return unavailable(reason)
    try:
        measure.calibrate(spec, backend=a.backend, runs=a.runs, limit=a.limit,
                          questions=[x.strip() for x in a.questions.split(",")] if a.questions else None,
                          workers=a.workers, out_dir=a.out, compare=a.compare, resume=a.resume, previous=prev,
                          recall=a.recall, holdout=a.holdout, disagree=a.disagree, write=a.write, cut=a.cut)
    except errors.AugurUnavailable as e:
        return unavailable(e)
    except (ValueError, OSError) as e:
        return bad_input(e)
    return 0


VERBS = (Verb("calibrate", "measure a backend on a labelled items file", run, args, backend=True),)
