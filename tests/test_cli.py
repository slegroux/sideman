"""The `sideman` command: install-live against temporary User Libraries.

No Live and no real home folder involved. Runs under pytest or as a script.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sideman import cli  # noqa: E402

SRC = Path(__file__).resolve().parent.parent / "remote_script" / "AbletonLOM"


class InstallLive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.lib = self.home / "Music" / "Ableton" / "User Library"
        self.lib.mkdir(parents=True)
        self.scripts = self.lib / "Remote Scripts"
        self.dest = self.scripts / "AbletonLOM"

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"HOME": str(self.home)}), \
                mock.patch.object(cli.sys, "platform", "darwin"), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["install-live", *args])
        return rc, out.getvalue(), err.getvalue()

    def assert_installed(self):
        self.assertFalse(self.dest.is_symlink())
        for name in ("__init__.py", "handlers.py"):
            self.assertEqual((self.dest / name).read_bytes(), (SRC / name).read_bytes())
        # nothing half-made is left where Live looks for scripts
        self.assertEqual([p.name for p in self.scripts.iterdir()], ["AbletonLOM"])

    def test_copies_into_the_default_library(self):
        rc, out, _ = self.run_cli()
        self.assertEqual(rc, 0)
        self.assert_installed()
        self.assertFalse((self.dest / "__pycache__").exists())
        self.assertIn(str(self.dest), out)
        self.assertIn("Control Surface", out)
        self.assertNotIn("--user-library", out)

    def test_says_so_when_it_had_to_create_the_library(self):
        self.lib.rmdir()
        rc, out, _ = self.run_cli()
        self.assertEqual(rc, 0)
        self.assert_installed()
        self.assertIn("--user-library", out)

    def test_second_run_replaces_its_own_copy(self):
        self.run_cli()
        (self.dest / "handlers.py").write_text("old")
        (self.dest / "gone_in_new_version.py").write_text("old")
        self.assertEqual(self.run_cli()[0], 0)
        self.assert_installed()
        self.assertFalse((self.dest / "gone_in_new_version.py").exists())

    def test_leaves_a_folder_it_did_not_make(self):
        self.dest.mkdir(parents=True)
        (self.dest / "mine.py").write_text("mine")
        rc, _, err = self.run_cli()
        self.assertEqual(rc, 1)
        self.assertIn("left alone", err)
        self.assertEqual([p.name for p in self.dest.iterdir()], ["mine.py"])

    def test_leaves_a_working_link(self):
        target = self.home / "checkout"
        target.mkdir()
        self.scripts.mkdir()
        self.dest.symlink_to(target)
        rc, _, err = self.run_cli()
        self.assertEqual(rc, 1)
        self.assertIn(str(target.resolve()), err)
        self.assertTrue(self.dest.is_symlink())
        self.assertEqual(list(target.iterdir()), [])

    def test_replaces_a_broken_link(self):
        self.scripts.mkdir()
        self.dest.symlink_to(self.home / "deleted")
        self.assertEqual(self.run_cli()[0], 0)
        self.assert_installed()

    def test_a_failed_copy_keeps_the_old_one(self):
        self.run_cli()
        (self.dest / "handlers.py").write_text("old")
        with mock.patch.object(cli.shutil, "copytree", side_effect=OSError("disk full")):
            rc, _, err = self.run_cli()
        self.assertEqual(rc, 1)
        self.assertIn("disk full", err)
        self.assertEqual((self.dest / "handlers.py").read_text(), "old")

    def test_a_failed_swap_puts_the_old_one_back(self):
        self.run_cli()
        (self.dest / "handlers.py").write_text("old")
        rename = Path.rename

        def fail_on_new(path, to):
            if path.name == "new":
                raise OSError("no")
            return rename(path, to)

        with mock.patch.object(Path, "rename", fail_on_new):
            self.assertEqual(self.run_cli()[0], 1)
        self.assertEqual((self.dest / "handlers.py").read_text(), "old")

    def test_user_library_elsewhere(self):
        other = self.home / "My Library"
        other.mkdir()
        self.assertEqual(self.run_cli("--user-library", str(other))[0], 0)
        self.assertTrue((other / "Remote Scripts" / "AbletonLOM" / "handlers.py").is_file())
        self.assertFalse(self.scripts.exists())

    def test_a_mistyped_library_is_refused(self):
        rc, _, err = self.run_cli("--user-library", str(self.home / "typo"))
        self.assertEqual(rc, 1)
        self.assertIn("no such folder", err)
        self.assertFalse((self.home / "typo").exists())


class Command(unittest.TestCase):
    def test_no_command_runs_the_server(self):
        serve = mock.Mock()
        with mock.patch.dict(sys.modules, {"mcp_server.server": mock.Mock(main=serve)}):
            self.assertEqual(cli.main([]), 0)
        serve.assert_called_once_with()

    def test_other_systems_must_name_the_library(self):
        with mock.patch.object(cli.sys, "platform", "win32"):
            with self.assertRaisesRegex(cli.InstallError, "--user-library"):
                cli.user_library(None)


if __name__ == "__main__":
    unittest.main()
