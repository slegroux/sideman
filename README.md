<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Sideman — an Ableton Live MCP server" src="assets/logo-light.svg" width="480">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/slegroux/sideman/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/slegroux/sideman/ci.yml?branch=main&label=CI"></a>
  <a href="LICENSE"><img alt="Licence: GPL-3.0" src="https://img.shields.io/github/license/slegroux/sideman"></a>
  <img alt="Ableton Live 12, any edition" src="https://img.shields.io/badge/Ableton%20Live-12%20%C2%B7%20any%20edition-1F1F22">
  <img alt="MCP server" src="https://img.shields.io/badge/MCP-server-1F6FEB">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB">
  <a href="https://slegroux.github.io/sideman/"><img alt="Landing page" src="https://img.shields.io/badge/site-slegroux.github.io%2Fsideman-D9432B"></a>
  <a href="https://glama.ai/mcp/servers/slegroux/sideman"><img alt="Sideman on Glama: score" src="https://glama.ai/mcp/servers/slegroux/sideman/badges/score.svg"></a>
</p>

<p align="center">
  <a href="https://slegroux.github.io/sideman/">Landing page</a> ·
  <a href="https://sideman-course.sideman-course.workers.dev/course/">Course</a> ·
  <a href="docs/TUTORIAL.md">Tutorial</a> ·
  <a href="docs/TOOLS.md">Tools</a> ·
  <a href="docs/PROTOCOL.md">Protocol</a> ·
  <a href="docs/COVERAGE.md">Coverage</a>
</p>

<p align="center">
  <a href="https://slegroux.github.io/sideman/demo.mp4"><img alt="Ableton Live's window: a four-bar loop is built from an empty Set, then a filter sweep is drawn into the bass clip, one step a bar" src="assets/demo.gif" width="830"></a>
</p>

Ask for a loop, then a filter sweep, and watch both appear in Live. Sideman
writes real clip automation, and can tell Claude what you change by hand.
Sped up here: [the full video](https://slegroux.github.io/sideman/demo.mp4) runs 57 seconds.

**You make the music; Claude is your sideman.** It takes on the tedious parts, such as naming, routing,
programming and drawing automation, and offers a part when you ask for one. The ideas and the final say
stay yours, and everything it makes is an ordinary track, clip or device you can edit by hand.

Sideman is an **Ableton Live MCP server** with complete Live Object Model coverage.

Most Ableton MCP servers hand-write a tool per feature, so what they reach
depends on what someone has written so far. This one exposes the
Live Object Model itself — the same generic `path` / `get` / `set` / `call`
contract Max for Live's `live.object` uses — so any property Live has is
reachable without shipping new code.

- **[Start here](https://slegroux.github.io/sideman/learn/make/00-start-here.html)** — three things to say to Claude, in ten minutes. No code.
- **[docs/TUTORIAL.md](docs/TUTORIAL.md)** — a 4-bar house loop as the tool calls Claude sends, one by one
- **[The free course](https://sideman-course.sideman-course.workers.dev/course/)** — a melodic house track from an empty Set in ten lessons, by talking to Claude; also as notebooks for programmers
- **[docs/TOOLS.md](docs/TOOLS.md)** — all 36 tools with signatures (generated)
- **[docs/PROTOCOL.md](docs/PROTOCOL.md)** — wire protocol, threading contract, how to add an op
- **[docs/CLIENT.md](docs/CLIENT.md)** — the `sideman.Live` Python client, method by method (generated)
- **[docs/CONVENTIONS.md](docs/CONVENTIONS.md)** — paths, `__path__`, batches vs transactions, observers, and the gotchas measured against Live
- **[skills/sideman/SKILL.md](skills/sideman/SKILL.md)** — path grammar for the model

## Why

Live 12.4.6 exposes **47 reachable types / 983 members** by measurement (see
`baseline/`). Coverage is measured, not claimed: a census of the running Live,
and a harness that checks every Live API attribute the Remote Script
competitors touch against it and exits nonzero if any is unaccounted for.
Method, numbers and what is out of scope: **[docs/COVERAGE.md](docs/COVERAGE.md)**.

## Architecture

```
Claude ──MCP──► mcp_server/server.py          36 tools
                    │ JSON/TCP :9878          (not 9877 — coexists with others)
                    ▼
                remote_script/AbletonLOM/
                    ├── __init__.py    thin socket shell   (restart Live to change)
                    └── handlers.py    LOM engine, 29 ops  (hot-reload, no restart)
```

**Threading contract:** accept-thread → client-thread → `schedule_message(0, task)`.
The Live API is only ever touched on Live's main thread; the client thread blocks
on a `Queue`. Violating this freezes the GUI.

**Hot reload:** `handlers.py` is re-`importlib.reload`ed by the `reload` op, so
engine changes need no Live restart. Only the socket shell does.

## Install

**Live version:** any Live 12 edition. **12.4 or later is recommended**: that is
where a transaction becomes one Cmd-Z, and where `insert_device`, `insert_chain`
and `replace_sample` exist. On older Live the same tools reach whatever that
Live exposes.

**Easiest:** tell Claude Code, or another AI agent that can run commands on your Mac:

> Set up https://github.com/slegroux/sideman for me

It runs the commands below ([AGENTS.md](AGENTS.md) has its instructions), then tells you the two steps only you
can do: turn Sideman on in Live's settings, and restart your agent.

**By hand** (macOS, with [uv](https://docs.astral.sh/uv/) and Claude Code):

```bash
uv tool install "sideman[listen] @ git+https://github.com/slegroux/sideman"
"$(uv tool dir --bin)/sideman" install-live
claude mcp add --scope user sideman -- "$(uv tool dir --bin)/sideman"
```

The second command copies the Remote Script into Ableton's User Library, and the
third registers the server. Then quit and reopen Live, pick **AbletonLOM** in **Settings → Link, Tempo & MIDI →
Control Surface**, restart Claude, and ask "What's in my Set?". If you moved
your User Library, add `--user-library PATH`. `install-live` never overwrites a
folder or a working link it didn't make. To update, run `uv tool upgrade
sideman`, then `install-live` again, and restart Live and Claude. Sideman isn't
on PyPI yet, so `uvx sideman` and `pip install sideman` don't work.

**Mac installer,** if you have Claude Code but would rather not install uv: download the `.pkg` from
[Releases](https://github.com/slegroux/sideman/releases), open it, and follow the
last screen. It installs into your home folder, needs no password, and brings its
own Python, but not the audio analysis tools yet. It is not yet notarized, so the first time macOS will refuse a
double-click: right-click the `.pkg` → **Open** → **Open**. On macOS 15 and later
that prompt is often not offered — open it once, then go to **System Settings →
Privacy & Security** and click **Open Anyway**.

**Developers,** to change the code: from a checkout, where edits to the Remote Script are live:

```bash
git clone <repo> && cd sideman
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip install -e . -c constraints.txt
./scripts/install.sh
```

`VIRTUAL_ENV` is explicit because `uv` may otherwise target a conda env.
`install.sh` symlinks the Remote Script into Ableton's User Library.

`constraints.txt` is the lock, and `uv run` does not read it. Run things with
`.venv/bin/python` or `./scripts/…`, not `uv run`. In this checkout `uv run`
writes a `uv.lock` of its own (ignored by git) and re-syncs `.venv` to it, so the
venv drifts off the lock and `scripts/test.sh` fails its env check. The fix is
the install line above.

Then in Ableton: **Preferences → Link, Tempo & MIDI → Control Surface** and pick
**AbletonLOM** in any free slot. Restart Live first if it was running when you
ran `install.sh` — Live only scans `Remote Scripts/` at startup.

Verify and capture the LOM map for your Live version:

```bash
./scripts/lomcli.py ping
./scripts/census.py           # writes baseline/lom_census_<version>.json
```

Register with Claude Code — **`--scope user`** matters, or the server is only
visible from this directory:

```bash
claude mcp add --scope user sideman -- "$PWD/.venv/bin/python" -m mcp_server.server
```

Or with Codex (the CLI or the ChatGPT desktop app), in `~/.codex/config.toml` —
absolute repo path, and keep the entry outside any managed block:

```toml
[mcp_servers.sideman]
command = "/absolute/path/to/repo/.venv/bin/python"
args = ["-m", "mcp_server.server"]
type = "stdio"
```

Optionally install the skill, which teaches the model the path grammar — the
one thing per-tool docstrings cannot carry:

```bash
./scripts/install.sh --skills   # symlinks into ~/.claude/skills and ~/.codex/skills
```

MCP servers load at client startup — **restart your session** before the tools
appear.

## Tools

36 tools. Generic first — the typed ones exist only where generic access
genuinely cannot work. Full signatures in **[docs/TOOLS.md](docs/TOOLS.md)**.

| Tool | Purpose |
|---|---|
| `lom_search` | Find paths by name or type. **Start here.** |
| `lom_describe` | Properties, children, functions, per-instance availability |
| `lom_get` / `lom_set` / `lom_call` | Read / write / invoke anything |
| `lom_get_batch` / `lom_set_batch` | Many ops, one round trip |
| `lom_transaction` | Several ops, one undo step (see caveat below) |
| `lom_canonical_path` | Resolve aliases (`view selected_track` → `tracks 3`) |
| `lom_count` / `lom_types` / `lom_ping` | Collection size / census / health |
| `clip_get_notes` / `add` / `modify` / `remove` | MIDI notes (typed) |
| `browser_list` / `browser_load` | Library, incl. VST/AU/VST3 |
| `clip_envelope_get` / `insert_step` / `clear` | Clip automation |
| `arrangement_create_clip` / `duplicate_clip` / `list_clips` | Arrangement authoring |
| `clip_set_warp_markers` | Audio warp map (typed — JSON cannot carry a WarpMarker) |
| `lom_observe` / `lom_poll_events` / `lom_observers` / `lom_unobserve*` | Change notification |
| `audio_analyze` / `audio_compare` / `mix_report` / `reference_profile` / `sample_analyze` / `sample_compare` | Loudness, peaks, spectrum and stereo of an audio file, vs a reference; per-section report of a capture, against a reference track's stems per section and per element against the kick; envelope, pitch and tone of a drum one-shot, and how a synth take differs from one (local; `listen` extra) |

**Sideman and Roadie.** Sideman measures what needs only Live and the Set's own signal: `audio_analyze`,
`audio_compare` and `mix_report` with no reference or an audio file. Analysis that needs a reference track's
profile, stems or samples (`reference_profile`, `sample_analyze`, `sample_compare`, and `mix_report` against a
profile, there called `session_compare`) lives in [Roadie](https://github.com/slegroux/roadie)'s MCP server,
`roadie mcp`. Roadie builds on `sideman.listen` and reaches Live only through `sideman.client`; Sideman imports
nothing from Roadie. Register both servers. Those four still work here for now and will be removed from Sideman
after one release that says so.

**Observers report changes *you* make in Live's window**, not only the ones
Claude made.

## Sideman on Glama

[Sideman's Glama listing](https://glama.ai/mcp/servers/slegroux/sideman) lets you browse all 36 tools and see their
quality score before you install. You can also open the server in [MCP Inspector](https://glama.ai/mcp/inspector),
but the tools that control Live only work on a Mac with Ableton Live running.

## Paths

Space-separated, zero-indexed, unquoted:

```
live_set
live_set tracks 0 mixer_device volume
live_set tracks 2 clip_slots 0 clip
live_app browser instruments
```

Roots: `live_set`, `live_app`, `app_view`.

## Three measured behaviours

**Availability is per instance, not per type.** A member can exist on a type but
raise on a given object — MIDI tracks have no `input_meter_left`, only the main
track has a `crossfader`. `lom_describe` reports these in an `unavailable` map
rather than pretending the type list is uniformly gettable.

**Undo grouping.** `lom_transaction` collapses its ops into one Cmd-Z. On Live
12.4+ that includes tempo, mixer volume, mute and device parameters. On older
Live those automatable parameters can need extra Cmd-Z, and the result's
`undo` field says so.

**Destructive calls are guarded.** Anything named `delete_*`, `remove_*` or
`clear_*`, plus `crop`, refuses to run through `lom_call` unless `expect` names
the target or `confirm=true`. `clip_remove_notes`, `clip_envelope_clear` and
`clip_set_warp_markers` skip this check for now. Derived from a
pattern, not a hand-kept list — the list had drifted, guarding two names Live 12
does not have while missing eleven it does.

## Tests

```bash
./scripts/test.sh
```

| Suite | Needs Live | Seam it covers |
|---|---|---|
| `tests/test_mcp.py` | no | MCP layer with a **stubbed socket** — op mapping, optional params, safe destructive defaults, error translation |
| `tests/test_handlers.py` | no | the **engine** (`handlers.py`) with a stub `Live` module and fake objects — undo classes on every mutating result |
| `tests/test_cli.py` | no | the `sideman` command — `install-live` against temporary User Libraries |
| `tests/test_e2e.py` | yes | **MCP layer → socket → Live** — the path Claude actually takes |
| `tests/test_client.py` | yes | the **Python client** (`sideman.client`) → Live — the surface the tutorial notebook uses |
| `tests/smoke.py` | yes | engine via a **raw socket** — all 29 engine ops (~70s; loads a real device, imports an audio file, cycles scratch tracks) |

The six cover deliberately different seams: `test_mcp`, `test_handlers` and `test_cli` never touch Live,
`smoke` never loads the MCP layer, `test_client` goes through the Python client,
and `test_e2e` exercises the MCP layer and Live together.

The Live-dependent suites create a scratch MIDI track (`__lomtest`, or
`__sideman_client` for the client suite) and delete it, so they work on an
all-audio Set. They refuse to delete a track whose
name changed underneath them, and never touch existing tracks.

CI runs what needs no Live: `test_mcp.py`, `test_handlers.py`, `test_cli.py`, the docs check, the dependency-lock
check and the coverage harness. A Remote Script cannot be exercised without its
host, so the other suites are integration by necessity.

## Troubleshooting

**`ConnectionRefusedError` / nothing on 9878** — Live is not running, or
`AbletonLOM` is not selected as a Control Surface. Restarting Live or switching
Sets can clear the slot. Check with:

```bash
grep "Control Surface" ~/Library/Preferences/Ableton/Live*/Log.txt | tail -7
```

**`claude mcp list` says `✔ Connected` but tools fail** — that tick only means
the stdio process launches. It says nothing about Live. `lom_ping` is the real
health check.

**Tools do not appear at all** — MCP servers load at client startup; restart the
session. If they only appear in one directory, the server was registered at
project scope: re-add with `--scope user`.

**`uv pip install` seems to do nothing** — if `CONDA_PREFIX` is set, `uv` targets
the conda env instead of `.venv`. Pass `VIRTUAL_ENV=.venv` explicitly.

**"has no member X"** — usually correct. Several properties from older Live
releases are gone in 12 (`follow_action_a`, `fade_in_start`, `freeze`,
`create_group_track`). `lom_describe` is the source of truth.

**After upgrading Live** — rerun `./scripts/census.py`. The coverage harness
validates against the census, so a stale one silently checks an API that no
longer exists.

## Development

```bash
./scripts/lomcli.py ping                       # health
./scripts/lomcli.py describe "live_set"        # explore
./scripts/lomcli.py reload                     # after editing handlers.py (warns if Live loads an installed copy)
./scripts/census.py                            # refresh the LOM baseline
./scripts/gen_docs.py                          # regenerate docs/TOOLS.md and docs/CLIENT.md
./scripts/coverage_harness.py                  # verify the superset claim
```

`lomcli.py` speaks the wire protocol directly, so the engine can be exercised
without the MCP layer in the way. See **[docs/PROTOCOL.md](docs/PROTOCOL.md)**
for the protocol and how to add an op.

Deliberately **no curated per-feature tool layer**. The plan called for ~30 sugar
verbs; at 36 generic tools that would mean 70, and tool overload degrades
selection. The skill buys the same ergonomics at zero tool cost.

## License

GPL-3.0-or-later — see [LICENSE](LICENSE). Use it, fork it, ship it; a
distributed modification stays open. The Remote Script imports Ableton's own
`_MxDCore` modules at runtime inside Live, as every Remote Script does; nothing
of Ableton's is in this tree.

<!-- mcp-name: io.github.slegroux/sideman -->
