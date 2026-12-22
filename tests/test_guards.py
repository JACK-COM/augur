"""Guards that had no test: the uninstall and install gates, the ledger's refusal of a link,
the thresholds lock, the retry and wait bounds, score's caps, and the laya worker's reuse
and line cap. Each fails when its guard is removed."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from tests.harness import AugurCase, unavailable

from augur import AugurUnavailable, ask, available, main
import _fsio
from augurlib import install, ledger, paths, thresholds
from augurlib.guided import guided_backend


class Guards(AugurCase):
    def write(self, backends, **top):
        (Path(self.home) / "augur.json").write_text(json.dumps({"backends": backends, **top}))

    def cli(self, argv, stdin=""):
        o, saved = io.StringIO(), sys.stdin
        sys.stdin = io.StringIO(stdin)
        try:
            with contextlib.redirect_stdout(o), contextlib.redirect_stderr(o):
                try:
                    code = main(argv)
                except SystemExit as e:
                    code = e.code
        finally:
            sys.stdin = saved
        return code, o.getvalue()

    # thresholds.record lock
    def test_thresholds_record_waits_on_its_lock(self):
        lock = thresholds.path().with_name("thresholds.json.lock")
        with mock.patch.object(thresholds, "LOCK_WAIT", 0.3):
            with _fsio.lock_file(lock, 1, lambda: RuntimeError("test lock")):
                with self.assertRaises(AugurUnavailable) as cm:
                    thresholds.record("b", "m", {"q": self.fruit["fruit"]}, {"q": {"threshold": 0.5}}, "x")
        self.assertIn("held by another augur", str(cm.exception))

    # uninstall gates, install guards
    def _install_env(self):
        d = Path(tempfile.mkdtemp(prefix="augur-inst-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "src").mkdir()
        (d / "src" / "augur.py").write_text("#!/usr/bin/env python3\n")
        bin_, venv = d / "bin", d / "venv"
        bin_.mkdir()
        venv.mkdir()
        (venv / "f").write_text("x")
        (bin_ / "augur").symlink_to(d / "src" / "augur.py")
        for k, v in (("HERE", d / "src"), ("BIN", bin_), ("LAYA_VENV", venv), ("PACKAGED", False)):
            p = mock.patch.object(paths, k, v)
            p.start()
            self.addCleanup(p.stop)
        return d, bin_, venv

    def test_uninstall_without_a_terminal_or_yes_removes_nothing(self):
        d, bin_, venv = self._install_env()
        with mock.patch.object(sys, "stdin", io.StringIO("")), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(install.uninstall(False, False), 1)
        self.assertTrue((bin_ / "augur").is_symlink() and venv.exists())

    def test_uninstall_yes_removes_link_and_venv(self):
        d, bin_, venv = self._install_env()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(install.uninstall(True, False), 0)
        self.assertFalse((bin_ / "augur").exists() or (bin_ / "augur").is_symlink())
        self.assertFalse(venv.exists())

    def test_install_leaves_a_regular_file_alone_and_a_packaged_install_alone(self):
        d, bin_, venv = self._install_env()
        (bin_ / "augur").unlink()
        (bin_ / "augur").write_text("mine")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(install.install(), 1)
        self.assertEqual((bin_ / "augur").read_text(), "mine")
        (bin_ / "augur").unlink()
        with mock.patch.object(paths, "PACKAGED", True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(install.install(), 0)
        self.assertFalse((bin_ / "augur").exists())

    # ledger
    def test_ledger_never_writes_through_a_link_and_never_fails_a_call(self):
        target = Path(self.home) / "victim"
        target.write_text("")
        (Path(self.home) / "usage.csv").symlink_to(target)
        ledger.log("b", "c", "m", 1, 1, 1.0)
        self.assertEqual(target.read_text(), "", "the ledger wrote through a planted link")

    def test_ledger_oserror_is_swallowed(self):
        (Path(self.home) / "usage.csv").mkdir()
        ledger.log("b", "c", "m", 1, 1, 1.0)     # must not raise

    # systemone retries
    @mock.patch("time.sleep", lambda s: None)
    def test_a_connection_reset_is_asked_again(self):
        import _web
        calls = []
        stub = self.stub

        def opener(req, timeout, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionResetError("reset")
            return stub(req, timeout)
        with mock.patch.object(_web, "open_url", opener):
            self.stub.answer = lambda state, qid, q: 0.9
            self.assertEqual(ask("x", self.fruit)["answers"]["fruit"]["noul"], 0.9)
        self.assertEqual(len(calls), 2)

    def test_a_server_asked_wait_is_capped(self):
        import _web
        from email.message import Message
        slept = []
        stub = self.stub
        n = []

        def opener(req, timeout, **kw):
            n.append(1)
            if len(n) == 1:
                h = Message()
                h["retry-after"] = "999"
                raise urllib.error.HTTPError(req.full_url, 429, "x", h, io.BytesIO(b"x"))
            return stub(req, timeout)
        with mock.patch.object(_web, "open_url", opener), mock.patch("time.sleep", lambda s: slept.append(s)):
            self.stub.answer = lambda state, qid, q: 0.9
            ask("x", self.fruit, timeout=60)
        self.assertEqual(slept, [30.0])

    @mock.patch("time.sleep", lambda s: None)
    def test_no_retry_once_the_whole_budget_is_nearly_spent(self):
        import _web
        made = []
        real = _web.Deadline

        class D(real):
            def left(self):
                return 0.5 if self is made[0] else super().left()
        orig_init = real.__init__

        def init(self, *a, **k):
            made.append(self)
            orig_init(self, *a, **k)
        with mock.patch.object(D, "__init__", init), mock.patch.object(_web, "Deadline", D):
            self.stub.script = [500] * 6
            self.assertTrue(unavailable(lambda: ask("x", self.fruit), "HTTP 500"))
        self.assertEqual(len(self.stub.calls), 1)

    def _spent_after_one_try(self, failure):
        """(message, tries) of an ask whose first try fails with `failure` and whose waits
        then spend the whole budget."""
        import _web
        made, tries = [], []
        real = _web.Deadline
        orig_init = real.__init__

        class D(real):
            def left(self):
                return 0.0 if self is made[0] and tries else super().left()

        def init(self, *a, **k):
            made.append(self)
            orig_init(self, *a, **k)

        def opener(req, timeout, **kw):
            tries.append(1)
            raise failure(req)
        with mock.patch.object(D, "__init__", init), mock.patch.object(_web, "Deadline", D), \
                mock.patch.object(_web, "open_url", opener), mock.patch("time.sleep", lambda s: None):
            with self.assertRaises(AugurUnavailable) as cm:
                ask("x", self.fruit)
        return str(cm.exception), len(tries)

    def test_a_spent_budget_is_never_given_a_fresh_timeout(self):
        from email.message import Message

        def http_500(req):
            return urllib.error.HTTPError(req.full_url, 500, "x", Message(), io.BytesIO(b"x"))
        for failure, last in ((http_500, "HTTP 500"), (lambda req: ConnectionResetError("boom"), "network: boom")):
            msg, tries = self._spent_after_one_try(failure)
            self.assertEqual(tries, 1, "an attempt ran after the call's budget was spent")
            for part in (last, "(retries exhausted)", "budget is spent"):
                self.assertIn(part, msg)

    # the keychain write: the key is never an argument, and nothing runs without a terminal
    def _store(self, tty, rc=0):
        from augurlib import keys
        from augurlib.backends import systemone
        ran, forgot = [], []

        def run(argv, **kw):
            ran.append(argv)
            return mock.Mock(returncode=rc)
        stdin = mock.Mock(isatty=lambda: tty)
        with mock.patch.object(keys.sys, "platform", "darwin"), \
                mock.patch.object(keys.shutil, "which", lambda c: "/usr/bin/security"), \
                mock.patch.object(keys.sys, "stdin", stdin), \
                mock.patch.object(keys.subprocess, "run", run), \
                mock.patch.object(keys, "_keychain_account", lambda s: "me"), \
                mock.patch.object(systemone, "forget", lambda: forgot.append(1)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = keys.store_key("b", {"keychain_service": "svc"})
        return code, ran, forgot

    def test_storing_a_key_without_a_terminal_runs_nothing(self):
        code, ran, _ = self._store(tty=False)
        self.assertEqual((code, ran), (2, []))

    def test_a_stored_key_is_never_an_argument_and_is_read_fresh(self):
        code, ran, forgot = self._store(tty=True)
        self.assertEqual(code, 0)
        self.assertEqual(ran, [["security", "add-generic-password", "-a", "me", "-s", "svc", "-U", "-w"]])
        self.assertEqual(forgot, [1], "the cached key was not dropped after storing a new one")

    def test_a_failed_keychain_write_reports_and_keeps_the_cache(self):
        code, _, forgot = self._store(tty=True, rc=1)
        self.assertEqual((code, forgot), (3, []))

    # score caps and catch-all
    def _req(self):
        return json.dumps({"questions": self.fruit, "text": "banana"}) + "\n"

    def test_score_refuses_more_requests_than_its_cap(self):
        from augurlib.commands import score
        with mock.patch.object(score, "REQUESTS_CAP", 2):
            code, out = self.cli(["score"], self._req() * 3)
        self.assertEqual(code, 2, out)

    def test_score_refuses_more_input_than_its_cap(self):
        from augurlib.commands import score
        with mock.patch.object(score, "INPUT_CAP", 10):
            code, out = self.cli(["score"], self._req() * 2)
        self.assertEqual(code, 2, out)

    def test_score_one_unexpected_error_is_one_error_line(self):
        import augurlib.client as c
        real = c.ask
        n = []

        def flaky(*a, **k):
            n.append(1)
            if len(n) == 1:
                raise RuntimeError("odd")
            return real(*a, **k)
        with mock.patch.object(c, "ask", flaky):
            code, out = self.cli(["score", "--workers", "1"], self._req() * 2)
        lines = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
        self.assertEqual(code, 3)
        self.assertEqual(lines[0], {"error": "RuntimeError"})
        self.assertIn("answers", lines[1])

    # laya
    def _worker(self, body):
        py = Path(self.home) / "py"
        py.write_text("#!/bin/sh\n" + body)
        py.chmod(0o755)
        self.write({"lay": {"type": "laya", "python": str(py), "checkpoint": "c"}})

    def test_laya_available_names_device_and_context(self):
        self._worker("read l\nprintf '%s\\n' '{\"model\":\"laya:c\",\"answers\":{\"fruit\":{\"type\":\"noul\",\"noul\":0.9}},"
                     "\"device\":\"mps\",\"max_len\":512}'\n")
        ok, reason = available("lay")
        self.assertTrue(ok and "mps" in reason and "context 512" in reason, reason)

    def test_laya_worker_is_reused_across_calls(self):
        import augurlib.backends.laya as lay
        lay._proc = None
        cnt = Path(self.home) / "starts"
        self._worker(f"echo x >> {cnt}\nwhile read l; do printf '%s\\n' '{{\"model\":\"laya:c\",\"answers\":{{\"fruit\":{{\"type\":\"noul\",\"noul\":0.9}}}}}}'; done\n")
        try:
            ask("x", self.fruit, backend="lay")
            ask("y", self.fruit, backend="lay")
        finally:
            if lay._proc:
                lay._proc.kill()
                lay._proc = None
        self.assertEqual(len(cnt.read_text().split()), 1)

    def test_laya_line_cap_cuts_an_endless_line_early(self):
        import augurlib.backends.laya as lay
        lay._proc = None
        self._worker("read l\nhead -c 3000000 /dev/zero | tr '\\0' x\nsleep 30\n")
        t0 = time.monotonic()
        self.assertTrue(unavailable(lambda: ask("x", self.fruit, backend="lay", timeout=20), "no whole answer"))
        self.assertLess(time.monotonic() - t0, 8)

    def test_an_entry_with_no_known_type_is_listed_and_replaceable_not_a_crash(self):
        self.write({"typeless": {"command": ["x"]}, "odd": {"type": "grpc"}})
        self.assertTrue(unavailable(lambda: ask("x", self.fruit, backend="typeless"), "names no `type`"))
        code, out = self.cli(["configure", "backend", "--list"])
        rows = {ln.split()[0]: ln for ln in out.splitlines() if ln.startswith("  ")}
        self.assertEqual(code, 0, out)
        for name in ("typeless", "odd"):
            self.assertIn("cannot run; `augur check` names the fault", rows[name])
        with mock.patch("sys.stdin", io.StringIO("4\nx\n\ntypeless\nn\n")), contextlib.redirect_stdout(io.StringIO()) as o:
            self.assertEqual(guided_backend(), 1)
        self.assertIn("typeless exists (no type, cannot run", o.getvalue())

    def test_a_blank_command_is_named_empty(self):
        self.write({"c": {"type": "command", "command": "  "}})
        self.assertTrue(unavailable(lambda: ask("x", self.fruit, backend="c"), "is empty"))

    def test_a_command_that_never_reads_a_big_input_reports_its_exit(self):
        self.write({"c": {"type": "command", "command": [sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(3)"]}})
        self.assertTrue(unavailable(lambda: ask("x" * 400000, self.fruit, backend="c"), "exited 3: boom"))

    def test_custom_live_check_reports_an_unavailable_backend(self):
        self.write({"c": {"type": "command", "command": [sys.executable, "-c", "import sys; sys.exit(3)"]}})
        (Path(self.home) / "check.json").write_text(json.dumps({"threshold": 0.5, "questions": self.fruit, "items": [
            {"id": "a", "text": "banana", "labels": {"fruit": True}}]}))
        code, out = self.cli(["check", "--live", "--backend", "c"])
        self.assertEqual(code, 3, out)


if __name__ == "__main__":
    unittest.main()
