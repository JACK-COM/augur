"""Writing Augur's files: the shared durable write (panoply-lib's fsio) and the lock held
across a manifest's read-modify-write.
"""
import _fsio

from . import errors
from . import paths

write_json = _fsio.write_json
LOCK_WAIT = 10


def manifest_lock():
    """Hold augur.json's lock across a read-modify-write, so two `configure` runs at once cannot
    each read the old file and the second write drop the first one's change. A holder only reads
    and writes a small file, so one still holding it after LOCK_WAIT seconds is stuck, and the
    error names the lock to remove."""
    lock = paths.home() / "augur.json.lock"
    lock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return _fsio.lock_file(lock, LOCK_WAIT, lambda: errors.AugurUnavailable(
        f"{lock} is held by another augur for over {LOCK_WAIT}s; if none is running, remove it"))
