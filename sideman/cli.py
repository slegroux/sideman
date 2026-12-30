"""The `sideman` command.

    sideman                 run the MCP server on stdio (what MCP clients start)
    sideman install-live    copy the Remote Script into Ableton's User Library

install-live copies where scripts/install.sh symlinks. A checkout stays put and
wants its edits live; an installed package can be upgraded, removed or cleaned
from a cache at any time, and a symlink into it would break Live without a word.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from importlib import metadata
from pathlib import Path

NAME = "AbletonLOM"
# Written into every copy we make. It is how a later run knows the folder is
# ours to replace; a folder without it is the user's and is never touched.
MARKER = ".installed-by-sideman"


class InstallError(Exception):
    """Something the user has to decide or fix. Nothing was changed."""


def version() -> str:
    try:
        return metadata.version("sideman")
    except metadata.PackageNotFoundError:
        return "unknown"


def script_source() -> Path:
    """The Remote Script: package data in a wheel, remote_script/ in a checkout."""
    here = Path(__file__).resolve().parent
    for src in (here / "_live" / NAME, here.parent / "remote_script" / NAME):
        if (src / "__init__.py").is_file():
            return src
    raise InstallError("this copy of Sideman has no Remote Script in it; reinstall the package")


def user_library(given: str | None) -> Path:
    if given:
        lib = Path(given).expanduser()
        # A typo would otherwise create a folder Live never looks in.
        if not lib.is_dir():
            raise InstallError("no such folder: %s" % lib)
        return lib
    if sys.platform != "darwin":
        raise InstallError("the default User Library location is only known on macOS; "
                           "pass yours with --user-library")
    return Path.home() / "Music" / "Ableton" / "User Library"


def install_live(library: Path) -> Path:
    """Copy the Remote Script into `library`; return where it went."""
    src = script_source()
    scripts = library / "Remote Scripts"
    dest = scripts / NAME
    if dest.is_symlink() and dest.exists():
        raise InstallError(
            "%s is a link to %s\n"
            "Sideman is already installed there, from a checkout or the Mac installer, so it was\n"
            "left alone. To use this copy instead, remove the link and run this again:\n"
            '  rm "%s"' % (dest, dest.resolve(), dest))
    if dest.exists() and not (dest / MARKER).is_file():
        raise InstallError(
            "%s already exists and wasn't put there by this command, so it was left alone.\n"
            "Move it out of Remote Scripts and run this again." % dest)

    scripts.mkdir(parents=True, exist_ok=True)
    # Copy first, swap after: a copy that fails halfway leaves the old one working.
    with tempfile.TemporaryDirectory(prefix=".sideman-", dir=scripts) as tmp:
        new, old = Path(tmp) / "new", Path(tmp) / "old"
        shutil.copytree(src, new, ignore=shutil.ignore_patterns("__pycache__"))
        (new / MARKER).write_text(version() + "\n", encoding="utf-8")
        if dest.is_symlink():  # dangling, checked above
            dest.unlink()
        elif dest.exists():
            dest.rename(old)
        try:
            new.rename(dest)
        except OSError:
            if old.exists():
                old.rename(dest)
            raise
    return dest


NEXT = """\
Installed Sideman's Remote Script (%(version)s):
  %(dest)s
%(note)s
Next:
  1. Quit and reopen Ableton Live.
  2. Settings > Link, Tempo & MIDI > Control Surface > AbletonLOM, in any free slot.
  3. If you haven't yet, register the server with Claude Code, then restart Claude:
       claude mcp add --scope user sideman -- "$(uv tool dir --bin)/sideman"

Run this again after updating Sideman, so Live gets the matching script."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sideman", description="Ableton Live MCP server. With no command, runs the server on stdio.")
    parser.add_argument("--version", action="version", version="sideman " + version())
    sub = parser.add_subparsers(dest="command", metavar="command")
    live = sub.add_parser("install-live", help="copy the Remote Script into Ableton's User Library")
    live.add_argument("--user-library", metavar="PATH",
                      help="Live's User Library, if you moved it (Live: Settings > Library)")
    args = parser.parse_args(argv)

    if args.command is None:
        from mcp_server.server import main as serve  # slow import, only the server needs it
        serve()
        return 0

    try:
        library = user_library(args.user_library)
        found = library.is_dir()
        dest = install_live(library)
    except (InstallError, OSError) as e:
        print("sideman: %s" % e, file=sys.stderr)
        return 1
    note = "" if found else (
        "\nThere was no User Library there yet, so its folder was created. If Live keeps yours\n"
        "somewhere else, run this again with --user-library PATH.\n")
    print(NEXT % {"version": version(), "dest": dest, "note": note})
    return 0


if __name__ == "__main__":
    sys.exit(main())
