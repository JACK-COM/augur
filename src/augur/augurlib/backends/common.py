"""What every backend type declares, and the pieces they share: the schema fragments, the
checks an entry's values pass, and the one reading of a backend's reply.
"""
import argparse
import json
import math
import os
import re
import urllib.parse

import _guard as guard
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from .. import errors

VAR_CHARS = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PRICE = {"type": "number", "description": "USD per million input tokens, for the usage ledger."}
TIMEOUT = {"type": "number", "description": "Seconds to wait for an answer (default 60)."}
TYPE = {"type": "string", "description": "The protocol this backend speaks: systemone, laya or command."}
WORKERS = {"type": "integer", "minimum": 1,
           "description": "How many calls `augur calibrate` and `augur score` make at once (default: 1 on this machine, else 6)."}
MODELS = {"type": "array", "items": {"type": "string"},
          "description": "Other models a request may name with `model`; the entry's own is always allowed."}


class Kind(NamedTuple):
    """One way a guided `configure backend` sets up an entry of this type. `run(ui, shipped)`
    asks its questions through `ui` (prompt, yes, choose) and returns (settings, suggested
    name), or None after saying why not; `shipped` is the shipped entry of this type's
    default name, if any. `named(ui, name, settings)`, when given, runs once the name is
    known and returns whether to store a key through macOS `security`."""
    label: str
    run: Callable[[Any, Optional[dict]], Optional[Tuple[dict, str]]]
    named: Optional[Callable[[Any, str, dict], bool]] = None
    declined: int = 2                     # the exit code when `run` returns None


class BackendType(NamedTuple):
    """A backend protocol, declared once: everything Augur does with an entry of this type
    reads it from here, so a new type is one module under backends/."""
    name: str
    schema: dict                                    # the entry's JSON schema, checked by its `type`
    ask: Callable[..., dict]                        # (cfg, state, questions, model, timeout, retries) -> reply
    describe: Callable[[dict], str]                 # one line for --list and the replace prompt
    flags: Tuple[str, ...]                          # entry keys `configure backend` sets by flag
    kinds: Tuple[Kind, ...] = ()                    # its entries in the guided menu
    available: Optional[Callable[[dict], Tuple[bool, str]]] = None   # None: ask one real question
    workers: Optional[int] = None                   # calibrate's ceiling on parallel calls; None: the caller's
    cold_start: Callable[[dict], bool] = lambda cfg: False   # whether a first call may load a model for minutes
    leftovers: Callable[[dict], List[str]] = lambda cfg: []  # what `uninstall` leaves for the user to remove
    # What saving `new` over `old` (the merged entry before, {} for a new one) would switch
    # on that a person must confirm: running a program, sending text off this machine,
    # sending a key. One line each; empty when nothing is. Raises ValueError for a setting
    # refused outright.
    gates: Callable[[dict, dict], List[str]] = lambda new, old: []
    own_model: Callable[[dict], Optional[str]] = lambda cfg: cfg.get("model")
    away: Callable[[dict], bool] = lambda cfg: False         # sends each text off this machine
    any_model: Callable[[dict], bool] = lambda cfg: False    # a request may name any model
    pool: Callable[[dict], int] = lambda cfg: 6              # parallel calls when none is asked for


# How each settable key reads on the command line: (flag, metavar, help), where the flag
# differs from `--<key>` or the key needs a converter. The help names the types that take it.
def positive(v: str) -> float:
    """argparse type: a finite number above zero, so `nan` never reaches the JSON and `0` never
    reads as unset."""
    try:
        f = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not a number") from None
    if not (math.isfinite(f) and f > 0):
        raise argparse.ArgumentTypeError(f"{v!r} must be a finite number above zero")
    return f


def price(v: str) -> float:
    """argparse type: a finite price, zero for a backend with no bill."""
    return 0.0 if v.strip() in ("0", "0.0") else positive(v)


FLAGS: Dict[str, Dict[str, Any]] = {
    "url": {"help": "the endpoint"},
    "model": {"help": "the model to ask; pin a version"},
    "keychain_service": {"flag": "--key-service", "metavar": "NAME", "help": "the macOS keychain service holding the key"},
    "env_key": {"flag": "--key-env", "metavar": "VAR", "help": "the environment variable holding the key"},
    "command": {"help": "the script, as one string split as a shell would"},
    "python": {"help": "the interpreter of a venv holding laya and torch"},
    "checkpoint": {"help": "the checkpoint to load"},
    "device": {"help": "cuda, mps or cpu"},
    "timeout": {"type": positive, "metavar": "S", "help": "seconds to wait for an answer", "common": True},
    "price_per_mtok": {"flag": "--price", "type": price, "metavar": "USD",
                       "help": "USD per million input tokens, for the usage ledger", "common": True},
}


def host(url: str) -> str:
    """`host:port` of `url`, the port explicit, so a key confirmed for one never goes to the other."""
    u = urllib.parse.urlparse(url)
    try:
        port = u.port or {"http": 80, "https": 443}.get(u.scheme, 0)
    except ValueError:
        port = 0
    return f"{(u.hostname or '').lower()}:{port}"


def off_machine(url: str) -> bool:
    return not guard.is_loopback(url)


def check_url(url: str) -> None:
    """A key belongs in the keychain or the environment, where Augur never prints it; a URL is
    printed by --list, so one carrying a password or a query string is refused."""
    u = urllib.parse.urlparse(url)
    if any(guard.INVISIBLE.__contains__(__import__("unicodedata").category(ch)) or ch.isspace() for ch in url):
        raise ValueError("--url carries a space, control or invisible character")
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"--url {url!r} is not an http(s) address")
    if u.username or u.password or u.query:
        raise ValueError("--url may not carry a username, password or query string; give the key with "
                         "--key-service or --key-env, and Augur sends it as a header")


def run_capped(argv: list, stdin: str, timeout: float, cap: int) -> Tuple[int, str, str]:
    """Run `argv` with `stdin`, its stdout cut at `cap` bytes (past it: ValueError, the
    process killed), within `timeout` (past it: subprocess.TimeoutExpired, killed).
    -> (exit code, stdout, the last 4 KB of stderr)."""
    import selectors
    import subprocess
    import time
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert p.stdin is not None and p.stdout is not None and p.stderr is not None
    try:
        # stdin is written inside the same timed loop as the reads: a script that never reads
        # it would otherwise block the write, and the timeout with it, past a 64 KB pipe
        todo = memoryview(stdin.encode("utf-8", "surrogatepass"))
        out, err, end = bytearray(), bytearray(), time.monotonic() + timeout
        sel = selectors.DefaultSelector()
        sel.register(p.stdout, selectors.EVENT_READ, out)
        sel.register(p.stderr, selectors.EVENT_READ, err)
        os.set_blocking(p.stdin.fileno(), False)
        sel.register(p.stdin, selectors.EVENT_WRITE, None)
        while sel.get_map():
            left = end - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(argv, timeout)
            for key, _ in sel.select(left):
                if key.data is None:              # stdin
                    try:
                        todo = todo[os.write(key.fd, todo[:65536]):]
                    except (BrokenPipeError, BlockingIOError) as e:
                        if isinstance(e, BlockingIOError):
                            continue
                        todo = todo[len(todo):]   # it stopped reading; its exit code says why
                    if not todo:
                        sel.unregister(p.stdin)
                        p.stdin.close()
                    continue
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                key.data.extend(chunk)
                if key.data is err:
                    del err[:-4096]
            if len(out) > cap:
                raise ValueError(f"printed more than {cap >> 20} MB")
        code = p.wait(max(0.0, end - time.monotonic()))
        return code, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        for f in (p.stdout, p.stderr):
            f.close()


def write_all(fd: int, data: bytes, end: float) -> bool:
    """Write `data` to a pipe by `end` (a time.monotonic() value): False when the reader
    took too little of it in time. A blocking write to a reader that never reads holds its
    caller forever once the pipe's 64 KB fill."""
    import selectors
    import time
    os.set_blocking(fd, False)
    view = memoryview(data)
    with selectors.DefaultSelector() as sel:
        sel.register(fd, selectors.EVENT_WRITE)
        while view:
            left = end - time.monotonic()
            if left <= 0 or not sel.select(left):
                return False
            try:
                view = view[os.write(fd, view[:65536]):]
            except BlockingIOError:
                continue
    return True


def parse(raw: Any) -> Any:
    """JSON from a backend, or unavailable: a body too deep to parse is a body that does not
    parse, never a RecursionError past the unavailable contract."""
    try:
        return json.loads(raw)
    except (ValueError, RecursionError, TypeError) as e:
        raise errors.AugurUnavailable(f"a reply that is not JSON: {guard.relay(str(raw)[:200], 220)}") from e


def count(v: Any) -> int:
    """A token count a backend reported: a whole number from zero to a trillion, else 0."""
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1e12 else 0


def reply(resp: Any, model: str, keep: bool = False) -> dict:
    """A backend's parsed reply as Augur returns it: `answers` an object, `usage` a count of
    input tokens, `model` what answered (else `model`); `keep` passes the reply's other keys
    through (laya's device and context). Any other shape is unavailable."""
    if not isinstance(resp, dict) or not isinstance(resp.get("answers"), dict):
        raise errors.AugurUnavailable(f"unexpected response shape: {guard.relay(resp, 200)}")
    usage: dict = resp["usage"] if isinstance(resp.get("usage"), dict) else {}
    out = dict(resp) if keep else {"model": None, "answers": resp["answers"]}
    out["model"] = guard.relay(resp.get("model") or model, 200)   # printed by check and logged
    out["usage"] = {"input_tokens": count(usage.get("input_tokens"))}
    return out
