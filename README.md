# nbs-agents

Run beamline agents alongside the Bluesky QueueServer.

nbs-agents is the base that agent packages build on:

- **Queue plans and helpers**: `open_agent` / `close_agent` blocks, with a
  `queue_stop` between them, so an agent owns a stretch of the queue.
- **`nbs-agents-runner`**: watches the Bluesky document stream, opens and
  closes agents as their blocks run, and records each agent's session in the
  agent log.
- **Agent log**: one JSON record per session in a Redis of its own, which the
  runner starts (`[agent_log]`).
- **Tiled login**: logs in to Tiled (Entra ID at NSLS-II) when needed, and keeps
  agents a read-only, expiring API key.
- **nbs-gui widgets**: the Agents Log tab and the agent block plan widget.
- **`nbs-agents init/check`**: one folder, `$NBS_AGENTS_HOME`, for every file.

Agents come from other packages, through entry points:

| Group | What it adds |
|---|---|
| `nbs_agents.agents` | an agent class, by the name `open_agent` uses |
| `nbs_agents.runner` | `plugin(runtime)` returning supervisor observers (`on_run_stop`, `on_agent_opened`, `on_agent_closed`, `shutdown`) |
| `nbs_agents.launchers` | `func(goal, budget)` returning `open_agent` parameters, offered by the Qt "New agent…" dialog |

`nbs-agents-gp` (Gaussian-process agents) is built this way. The Claude agents
and the beamline assistant ship with nbs-agents itself, behind the
`[assistant]` extra (see below); `sst-assistant` adds the SST specifics.

## Installation

```bash
git clone https://github.com/xraygui/nbs-agents.git
cd nbs-agents
pixi install
```

Usually nbs-agents is installed as a dependency of an agent package, whose
own `init` and `check` run nbs-agents' first.

## Beamline startup

Import the control plans in the beamline IPython startup:

```python
from nbs_agents.load import load_plans
load_plans(globals())
```

## Setting up an account

Everything lives under `$NBS_AGENTS_HOME` (default `~/.nbs-agents`), with one
folder per beamline:

```
<beamline>/
    config/   nbs-cli.toml (settings)                                mode 700
    state/    agent-log/ (the agent log's Redis snapshot),
              tiled-agent/ (the agents' Tiled key, mode 700)
    data/     shared data such as attachments and knowledge-base notes
    work/     agent working folders and logs
tiled/        your Tiled login, shared by every beamline (mode 700)
```

```bash
pixi run nbs-agents init --beamline sst1 --tiled-uri https://... --tiled-path BEAMLINE/raw
$EDITOR ~/.nbs-agents/sst1/config/nbs-cli.toml     # beamline addresses
pixi run nbs-agents check                          # files, permissions, services
pixi run agent-runner                              # or assistant-runner; see "Running it" below
```

Every command takes `--beamline NAME` (or `$NBS_BEAMLINE`). With only one
beamline set up it may be left out; with several, a command that isn't told
which one stops and lists them (`nbs-agents beamlines`). The runner passes its
beamline on to the agents it starts. `nbs-agents paths` prints every location,
and `nbs-agents tiled-login` logs in to Tiled ahead of time. Settings come from
`$NBS_CLI_CONFIG` or the beamline's `config/nbs-cli.toml` (table `[nbs_cli]`),
overridden by `NBS_<NAME>` environment variables; see
`nbs_agents.config.AgentsConfig`.

### Agent log

Each session is a JSON record under `{prefix}AGENT{agent_uid}`: `goal`,
`status`, `budget`, `opened`, and an append-only `log` of
`{t, kind, text, ...refs}` (see `nbs_agents.agentlog`). By default the runner
starts `redis-server` on 127.0.0.1:60740 (from the pixi environment) and keeps a
snapshot in the beamline's `state/agent-log`; no `[agent_log]` table is needed.
For another port, or a Redis that runs elsewhere:

```toml
[agent_log]
host = "agents.example"    # default 127.0.0.1
port = 60741               # default 60740
serve = false              # default true: the runner starts it
```

nbs-agents never reads or writes a beamline Redis. A beamline package whose
nbs-gui finds the agent log there (sst-assistant) publishes its address from a
runner plugin (`nbs_agents.agentlog_store.publish_location`).

### Tiled login

Each install names its Tiled server and run catalog (`tiled_uri`,
`tiled_path`). When the server needs a login, the runner starts one: Tiled
prints a link and code and opens a browser, and the runner publishes the link
in the agent log for web pages to show. The login is cached in `$NBS_AGENTS_HOME/tiled`.
From it the runner makes agents a read-only (`read:metadata`, `read:data`) API
key that expires after `tiled_key_lifetime_s`, renews it, and revokes it on
exit (`state/tiled-agent/api-key.json`). A fixed `TILED_API_KEY` skips this.

## Claude agents and the beamline assistant

The `[assistant]` extra (`pip install nbs-agents[assistant]`: fastapi, uvicorn,
matplotlib, pyyaml, pyepics) adds Claude Code agents:

- **Steerable Claude agents**: an operator opens a session with a goal (nbs-gui
  "New agent…", the web page, or `nbs-cli open`); `nbs-agents-runner` starts
  Claude Code (`claude-beamline`), which plans and queues measurements through
  `nbs-cli`.
- **The beamline assistant**: a read-only Claude that triages every run, posts
  summaries, advice and alerts, and answers operator questions. Triage gives
  each run a run type (`generic`, `count`, `scan`, `fly`, `grid`, `xas`, or a
  plugin's) whose checks raise the
  alerts and flags; `[assistant.triage] disable = ["generic.short_run", ...]`
  switches checks off, and `[assistant.triage.generic]` (`norm_drop_fraction`,
  `history_runs`, `short_run`, `low_signal`) and `[assistant.triage.xas]`
  (`min_jump_to_noise`, `change_fraction`) hold their thresholds.
- **`nbs-cli`**: the command-line interface agents use for the QueueServer,
  runs, devices, the agent log and the knowledge base.
- **`nbs-agents-web`**: a web page for watching and steering agents.
- **nbs-gui Assistant tab** (`nbs-agents-assistant`).
- **`nbs-agents-assistant init/check/runner/timing`**: nbs-agents' own
  `init`/`check` plus the assistant's settings, token, workdir and checks.

nbs-agents registers them through its own entry points (the `claude` agent,
runner plugin and launcher). A beamline package adds its specifics through these
groups:

| Group | What it adds |
|---|---|
| `nbs_agents.config_defaults` | a dict of tables (`{"nbs_cli": {...}, "assistant": {...}}`) of default settings, under the config file and `NBS_*` variables |
| `nbs_agents.run_types` | a `RunType` (`nbs_agents.runtypes`): which runs it fits, the reduce operations it runs, its checks, run line and plot recipe; replaces a built-in type (`generic`, `count`, `scan`, `fly`, `grid`, `xas`) of the same name |
| `nbs_agents.reduce_ops` | a `ReduceOp` (`nbs_agents.reduce.ops`): a deterministic reduction run types name, and `nbs-reduce op NAME RUN` runs |
| `nbs_agents.sample_layout` | `layout(samples)` for `nbs-cli samples --layout` |
| `nbs_agents.skill_addenda` | a folder of `<skill-name>.md` files appended to the bundled skills |
| `nbs_agents.assistant_roles` | a `Role` class (`nbs_agents.assistant.roles`) by kind: a new kind adds a role type, a built-in's kind (`summarizer`, `digest`, `headless`, `plotter`, `health`, `integrity`) replaces it |
| `nbs_agents.beamline_info` | a `BeamlineInfo` provider: the beam map, device descriptions, samples, plan time estimates, XAS plans and `add` warnings |
| `nbs_agents.settings` | extra `[nbs_cli]` settings and their defaults, in `config.extra` |
| `nbs_agents.sandbox_paths` | files the package's nbs-cli needs inside bwclaude, such as a password file |

sst-assistant uses them all (its provider reads nbs-bl's status dicts from the
beamline Redis, whose `redis_*` settings it adds), and wraps
`nbs_agents.assistant.admin.main` as `sst-assistant` with its own config presets.

nbs-agents itself knows only the QueueServer, the document stream, Tiled, its
own agent-log Redis and, with `beam_map_file`, a few EPICS status PVs. `nbs-cli
state` lists what the beamline's provider adds under `capabilities`: `beam_map`
(`beam`, `diagnose`, device nodes), `devices` (`device`), `samples`, `estimates`,
`xas_plans`, and `status_pvs`. Verbs that need a missing one say it is not
available at this beamline.

#### Running it

The pixi tasks are the same in nbs-agents (its default environment has the
`[assistant]` extra) and in sst-assistant, which runs `sst-assistant` where
this table says `nbs-agents-assistant`:

| Task | Command | What runs |
|---|---|---|
| `pixi run init` | `nbs-agents-assistant init` | nbs-agents' init, then the assistant's settings, token and workdir |
| `pixi run check` | `nbs-agents-assistant check` | nbs-agents' checks, then the assistant's |
| `pixi run timing` | `nbs-agents-assistant timing` | where the newest Claude call's time went |
| `pixi run agent-runner` | `nbs-agents-assistant runner` | the runner with Claude drivers and the assistant |
| `pixi run agent-web` | `nbs-agents-web` | the web page |
| `pixi run assistant-runner` | `nbs-agents-assistant runner --assistant-only` | the runner with the assistant only (`NBS_DRIVERS=false`) |
| `pixi run assistant-web` | `nbs-agents-web --assistant-only` | the web page, assistant only |

Each takes `--beamline NAME`. `nbs-agents-assistant runner` is `nbs-agents-runner` plus the
`--assistant-only` switch; run the runner through it (or these tasks) rather
than `nbs-agents-runner` directly.


#### Extending the assistant

The assistant is a harness (`nbs_agents.assistant.harness.Assistant`) that
routes events to roles, launches their Claude calls and carries out what they
return. What a role does, what a run is and how it is reduced are classes a
beamline package can add or replace by name, without changing nbs-agents.
sst-assistant is the worked example: its `xas` run type
(`sst_assistant.runtypes:SstXasRunType`) subclasses the built-in to add the
reference-edge check, and lists its `ref_edge` reduce operation
(`sst_assistant.reducers:RefEdge`).

**Roles** (`nbs_agents.assistant.roles`). Each `[assistant.roles.NAME]` table
picks a class with `kind` (`worker` is its old name); the chat role's two
classes, without and with a driver session, come from `[assistant.manager]`
(`idle = "summarizer"`, `driver = "digest"`). A `Role` subclass sets `kind`
and overrides what it needs:

| Method | Called | Returns |
|---|---|---|
| `accept(event)` | under the lock, for each event routed to it | `Accepted.QUEUE` (wait for a call), `DONE` (handled without a model) or `DROP` |
| `on_tick(now)` | under the lock, each timer tick | events and actions |
| `plan_call(events)` | outside the lock, for a batch of queued events | a `CallSpec` (prompt, model, skill), or None for no call |
| `prompt(events)`, `instructions(events)`, `snapshot_parts()`, `model_for(events)` | by the default `plan_call` | the prompt, the role's own lines, the snapshot parts it shows, the model |
| `on_call_done(result)` | under the lock, when its call ended | actions |
| `start()`, `stop()` | with the runner | for a role with its own thread (the plotter) |

`takes_directives = False` keeps confirmed free-text directives out of its
prompt (the plotter's: it takes plot settings instead). A role sees the
assistant only through its `RoleContext` (`self.ctx`): the clock, beamline,
config and workdir, its record and saved state, the driver sessions, its
active directives, `takes(kind)`, `busy(kind)`, `quiet_since(kind)` and a
prompt `snapshot`. Actions are dataclasses in `nbs_agents.assistant.types`:
`Post` (a record entry), `Tile`, `Emit` (an event, optionally to one role),
`Reply` (to another role's request), `Note`, `State` (saved across a
restart), `Tag` and `NotebookEntry`. Return them from `on_tick` and
`on_call_done`; from a role's own thread, hand them to `ctx.emit`, which takes
the lock; from `accept` or `on_tick`, `ctx.queue` carries them out at once.

The lock rule: one lock guards the harness's tables and is never held across
slow work. Code under it (`accept`, `on_tick`, `on_call_done`) must not
block; record writes, tiles, launches and prompts run after it is released
(`Assistant.after`). A role's thread never touches the harness except through
`ctx.emit`. Each event kind (`run`, `alert`, `flag`, `group_end`, `checkin`,
`digest`, `beam`) goes to exactly one role, and there is exactly one chat
role; the config is checked for both at start-up.

**Run types** (`nbs_agents.runtypes`). Every finished run is classified into
one type: each type's `match(start, ctx)` scores it (0 for no), the highest
wins, and a tie goes to the type registered later, so a plugin beats a
built-in. `generic` always scores 1. The built-ins:

| Type | Matches | Reduces | Plot recipe |
|---|---|---|---|
| `generic` | every run (1) | `stats` | hinted detectors in panels |
| `count` | no scan axis (2) | `stats` | ≤5 points: a table on the tile and bars; more: panels against time |
| `scan` | one axis, not energy (2) | `stats`, `peak` | panels against the motor, peaks on the tile |
| `fly` | `maximizer_args` or a fly plan (3) | `stats`, `peak` | the maximized channel, its maximum marked |
| `grid` | two axes, or a 2-D `shape` (3) | `stats` | a heatmap per detector |
| `xas` | `scantype = "xas"` (3), an energy axis or a plan-table XAS plan (2) | `stats`, `xas_edge` | edge-step normalized and raw; repeats averaged |

A `RunType` subclass sets `name`, `reduce` (operation names, in order),
`label_keys` (start-document keys that join the group key, such as `edge`),
`summary_kind` (the summary's `kind`, its name by default) and `defaults`
(settings under `[assistant.triage.NAME]`), and overrides `match`,
`reduce_keys` (the keys its operations work on), `check(facts, history,
ctx)` (a list of `Finding`s: `alert`, `flag` or `info`, with a code such as
`xas.low_jump_to_noise` that `[assistant.triage] disable` names),
`summary`, `describe` and `plot_recipe`. A `PlotRecipe`
(`nbs_agents.runtypes.plot`) gives the plot `kinds`, which `signals`
(`keys`: the spectroscopy key rules and the plotter's model call when they are
ambiguous; `hinted`; `max_channel`), the `x` axis (`axis`, `time`, `point`),
the summary `analysis` (`edge`, `peak`, `stats`), `mark_max`, `average` and
`table_points`. The generic checks (exit status, non-finite points, beam,
short runs, normalization drop) run on every run whatever its type.

**Reduce operations** (`nbs_agents.reduce.ops`). A `ReduceOp` subclass sets
`name` and `doc` and is called as `op(data, keys, params)` with the run's
arrays and a `ReduceKeys`; it returns a JSON-able dict, deterministically.
The built-ins are `stats`, `xas_edge` and `peak`. Run types list them by
name, the assistant keeps their outputs as the run's metrics, and
`nbs-reduce op NAME RUN` runs one by hand. Parameters come from
`[assistant.triage.TYPE.OP]`.

Register them in the beamline package's `pyproject.toml`:

```toml
[project.entry-points."nbs_agents.run_types"]
xas = "sst_assistant.runtypes:SstXasRunType"       # replaces the built-in xas

[project.entry-points."nbs_agents.reduce_ops"]
ref_edge = "sst_assistant.reducers:RefEdge"

[project.entry-points."nbs_agents.assistant_roles"]
integrity = "my_beamline.roles:Integrity"          # replaces a built-in role kind
notes = "my_beamline.roles:Notes"                  # a new kind: [assistant.roles.notes] kind = "notes"
```

`tests/test_plugin_run_type.py` takes a plugin run type and reduce operation
through classification, reduction, checks, the plotter and `nbs-reduce
--type`; `tests/test_assistant_role_classes.py` replaces a built-in role and
adds one.

### nbs-cli

`nbs-cli` lets something outside the supervisor (Claude in a terminal, a script,
or a person) read the beamline and drive its own agent block. Every command
prints one JSON document; errors print `{"error": ...}` and exit 1.

| Command | What it does |
|---|---|
| `nbs-cli state [--full]` | Manager state, beam at the endstation, running item, the session's block and budget, other queue counts, samples, plans, recent run summaries, and `capabilities` (below) |
| `nbs-cli beam [--map]` | Whether beam is expected at the endstation and why not, from the beamline's beam map; `--map` adds every node's upstream, children and status |
| `nbs-cli plans [name]` | Allowed plans and XAS edges, or one plan's parameters, docstring and time-estimate rule |
| `nbs-cli run [ref] [--data] [--plot f.png]` | One run (uid, uid prefix, scan id, or `-1`) with a reducer summary |
| `nbs-cli runs [-n 10] [--mine]` | Recent run summaries |
| `nbs-cli wait [--until run\|idle\|change] [--timeout 600]` | Block on the document stream; returns finished-run summaries |
| `nbs-cli open --goal "..." [--budget 2h]` | Queue `open_agent("claude")`, `queue_stop`, `close_agent` and start the queue if it is at the head |
| `nbs-cli add <plan> [v ...] [k=v ...] --reason "..." [--dry-run]` | Insert a plan before the session's `queue_stop`, tagged with `agent_uid`, `agent_sequence`, `agent_reason`; checks the allowlist and budget; starts the queue if it is idle at this session |
| `nbs-cli devices [--movable]` | Devices the QueueServer user group may pass to plans (motors, detectors) |
| `nbs-cli remove <item_uid> --reason "..."` | Remove a pending item, only from the session's own block |
| `nbs-cli note "..."` | Append a note to the agent log |
| `nbs-cli ask "..."` | Ask the operator a question; the session shows as waiting for input until they reply |
| `nbs-cli finalize --summary "..." [--drop-pending]` | Log a summary, remove the session's `queue_stop` and let the queue run to `close_agent` |
| `nbs-cli log [--all]` | Agent-log records |
| `nbs-cli tell "..."` | Operator: leave a message for the running session |
| `nbs-cli stop [--reason "..."]` | Operator: ask the running session to wrap up |

Operators steer a running session through its agent log, from the nbs-gui
Agents Log tab or with `tell`/`stop`. `state`, `wait` and `add` return any
unseen operator messages under `operator`, `wait` returns early with reason
`operator_message` when one arrives, and once a stop is requested `add` is
refused and the session should `finalize`.

The Agents Log tab picks a session from a drop-down and shows its notes,
questions, operator messages and final summary as a conversation, above a table
of the rest of the log (plans added and removed, runs, status). After `ask`,
the record's `awaiting_input` field is set until the next operator message,
stop, `finalize` or `close`; meanwhile the tab shows an amber "waiting for your
input" banner and counts waiting agents in its title.

### nbs-reduce

`nbs-reduce` (the `[reduce]` extra) reduces and plots runs read from Tiled. It
never touches the QueueServer, the document stream or EPICS, and never prints a
PV name, so it is safe for any agent and for people in a terminal. Every command
prints JSON (`--text` for people); errors exit 1.

| Command | What it does |
|---|---|
| `nbs-reduce keys RUN` | Each data key's role (detector or motor), `_desc`, hints and a signal check (zero, flat, no structure, clipped, non-finite), then the keys the rules settle |
| `nbs-reduce summary RUN [--signal K] [--norm K] [--type T] [--analysis edge\|peak\|stats]` | For a spectrum: edge jump, e0, noise, jump to noise, pre/post-edge slopes and curvature, and surprise flags. For a count, scan, fly scan or grid: each detector's check and, along a scan, its peak (max and where, FWHM, plateau, centroid, max at the edge) |
| `nbs-reduce op NAME RUN [--param NAME=VALUE]` | One reduce operation (`stats`, `xas_edge`, a plugin's), as the assistant's triage runs it; `op list` names them |
| `nbs-reduce norm RUN [...] [-o FILE.csv]` | Signal over normalization, and edge-step normalized |
| `nbs-reduce compare RUN --to RUN\|ref:ID` | Energy shift, scale and residual against another run or a reference scan |
| `nbs-reduce plot RUN [RUN...] -o FILE.png [--kind ratio\|normalized\|raw\|panels\|map\|bars] [--mark-max]` | Overlay with a caption naming the keys; `panels` puts each detector in its own panel, `map` draws a grid scan's heatmap (snaking and short grids handled), `bars` each detector's mean |

Each run is reduced as its run type (above; `--type` picks one). A count,
scan, fly scan or grid has its keys chosen without guessing and is never
ambiguous: the maximized channel for a fly scan, else the hinted 1-D
detectors other than setpoints, images, the reference and the axes (a
camera's total and centroids only), raw against the motor, or time for a
count; `--signal`, `--norm`, `--x` and a `[reduce.defaults]` rule with a
signal still come first.

For a spectrum it never guesses which keys to use. The signal and normalization are each
settled by the first of: `--signal`/`--norm`; a `[reduce.defaults.<plan or
scantype>]` rule whose `when` matches the run's baseline at its start; the
detector roles the run recorded (nbs-bl's `plot_hints`: `primary`,
`normalization`, `reference`); the `[nbs_cli]` `signal`/`norm`; the run's hints (the one hinted key with the
`intensity_detector` role is the normalization, and the one hinted detector left
besides it and the `reference` key is the signal). Otherwise it exits 3 with
`"ambiguous": true` and the candidates.

```toml
[reduce]
devices_file = "~/profile/startup/devices.toml"   # _desc and _role only
# min_jump_to_noise = 10.0, max_pre_edge_slope = 0.3, max_post_edge_slope = 0.5,
# max_pre_edge_curvature = 0.3, norm_drop_fraction = 0.5 (surprise flag thresholds)

[[reduce.defaults.c_xas]]
when = {beam_map_screen_status = "in"}            # baseline reading at the run's start
signal = ["screen_diode"]
norm = "i0"

[[reduce.defaults.c_xas]]
signal = ["sc"]
norm = "i0"
```

nbs-cli's run summaries and the assistant use the same reducers
(`nbs_agents.reduce.metrics`).

#### A steerable Claude Code agent

`src/nbs_agents/assistant/skills/beamline-steering/SKILL.md` is a Claude Code skill that teaches the
driving loop with no beamline-specific task: open a session, wait for the
operator, plan measurements with them through the log, queue plans with
reasons, and finalize when told to stop. `claude-beamline` writes it (and the
beamline-knowledge skill) into the agent's working folder, with any beamline
addenda appended; outside a sandbox you can also link it into your skills:

```bash
ln -sfn "$PWD/src/nbs_agents/assistant/skills/beamline-steering" ~/.claude/skills/beamline-steering
```

Then start an agent from any folder with `claude-beamline` (interactive) or
`claude-beamline --headless` (`claude -p`, stream-json); the console script
runs the bundled `src/nbs_agents/assistant/scripts/claude-beamline` with
`NBS_ENV_DIR` set to its python environment. It puts that environment's
`nbs-cli` on PATH and allows only `nbs-cli` commands. Steer it from the Agents
Log tab or with `nbs-cli tell`.

`claude_sandbox` (`[nbs_cli]`, `NBS_CLAUDE_SANDBOX` or `--sandbox`) picks the
wrapper: `none` (the default) runs Claude directly, `bwclaude` runs it inside
bwclaude from n2snscripts, through the NSLS-II API gateway, with the python
environment, its editable sources, the config and the agents' folders mounted.
`nbs-agents-assistant check` fails while bwclaude or the gateway key is
missing, when the sandbox is bwclaude.

bwclaude runs Claude in a network namespace of its own (pasta): outbound
connections work, but services on this machine's loopback do not. List their
ports in `claude_host_ports` and `claude-beamline` opens each one into the
sandbox (`bwclaude --host-port`); `check` warns about any QueueServer, console,
Tiled, Redis or agent log address on localhost whose port is missing.

```toml
[nbs_cli]
claude_sandbox = "bwclaude"
claude_host_ports = [60615, 5578, 8000, 60740]   # qs_addr, zmq_addr, tiled_uri, agent log
```

Readings the assistant must always see, even with no Bluesky session
publishing them, are read straight from EPICS: name them in the `[status]`
table of the profile's `beam_map.toml`, and `beam` and `state` report them
under `status`: numbers with their units, enums as their state strings.

```toml
# beam_map.toml
[status.ring_status]
pv = "SR-OPS{}Mode-Sts"
desc = "Beam operation status"     # optional; reported with the value

# nbs-cli.toml
[nbs_cli]
beam_map_file = "/path/to/profile_collection/startup/beam_map.toml"
epics_ca_addr_list = "..."      # bwclaude drops EPICS_CA_* from the environment
```

Where managed settings turn on Claude Code's own Bash sandbox (as on the SST
workstations), every command it runs has no network. `claude-beamline` passes
`--settings` with `"excludedCommands": ["nbs-cli *"]` so that nbs-cli calls run
outside it, still inside bwclaude. Only a bare `nbs-cli ...` call matches: a
redirect, pipe or `&&` keeps the call sandboxed, and the skills say so.

`open` needs `nbs-agents-runner` running: its `ExternalAgent` (registered as
`external` and `claude`) holds the block open and records the session.

#### Where a call's time goes

`nbs-agents-assistant timing [--beamline NAME]` reads the newest
Claude call log, or the logs you name (`-n 5` for the five newest), and splits
its time into startup, model (waiting on the API with no tool running) and
tools, with the slowest tool calls:

```
claude-assistan-20261103-131605.log
  74.7 s total, 16 turns, API 70.1 s, $0.49
  startup (launch to first model output): 7.5 s
  model (no tool running):               63.4 s
  tools (a tool running):                5.8 s
  slowest tool calls:
       3.6 s  nbs-cli state
```

#### Assistant only

To run the read-only assistant without any Claude agent that drives the
beamline, set

```toml
[nbs_cli]
drivers = false        # or NBS_DRIVERS=false
```

or start the runner and web page with `--assistant-only`:

```bash
nbs-agents-assistant runner --assistant-only
nbs-agents-web --assistant-only
```

The runner then launches no driver and closes any `claude` session as soon as
it opens (releasing its `queue_stop`), "New agent…" is refused (the web page
hides it), and `nbs-cli` refuses every verb that queues or steers, as in the
assistant role. `nbs-agents-assistant check` shows "drivers off". For a hard
guarantee, also give the driver's QueueServer group (`qs_user_group`) no
allowed plans.

#### Starting a Claude agent from nbs-gui

The Agents Log tab has a **New agent…** button next to the Agent picker. It asks
for a goal (required), an optional budget such as `90m` or `2h`, and whether to
start the queue if it is idle. It queues
`open_agent("claude", {"goal": ..., "budget": {"time_s": ...}, "launch": true})`,
`queue_stop` and `close_agent` at the back of the queue (the same helper
`nbs-cli open` uses), and starts the queue only if the block is at its head.
The tab shows whether the runner's heartbeat is fresh; the button is disabled
while the runner is down. The Agent Block plan widget offers the same `claude`
block (goal and budget) without starting the queue.

When that `open_agent` runs, `nbs-agents-runner` starts Claude itself:
`claude_command --headless` in `claude_workdir`, with `NBS_AGENT_UID`,
`NBS_AGENT_GOAL` and `NBS_DRIVER` set, stdout and stderr in a per-session file in
`claude_log_dir`. `claude-beamline` sees `NBS_AGENT_UID`, attaches to the
open session instead of calling `open` (nbs-cli reads `NBS_AGENT_UID` as the
default `--agent-uid`), and plans the goal with the operator before queueing.
The session record gets `driver` and `launch` (`pid`, `command`, `workdir`,
`log_path`), and the log gets `launch` entries when Claude starts and exits, or
an `error` entry if it cannot start (the runner keeps going). When the session
closes, the runner sends Claude SIGTERM, then SIGKILL after
`claude_stop_timeout_s`. Stopping the runner leaves a launched Claude running.

So the runner must run on a host where `claude` is installed and logged in, with
the beamline-steering skill linked into `~/.claude/skills`. Launch settings, in
`[nbs_cli]` or as `NBS_CLAUDE_*` variables:

```toml
claude_command = "claude-beamline"            # empty turns launching off; a bare name not
                                              # on PATH is taken from the bundled scripts
claude_workdir = "$NBS_AGENTS_HOME/work/sessions/{uid8}"   # default; {uid}, {uid8} filled in
claude_log_dir = "$NBS_AGENTS_HOME/work/logs"               # default
claude_stop_timeout_s = 10.0
```

Settings come from `$NBS_CLI_CONFIG` or `config/nbs-cli.toml` under `$NBS_AGENTS_HOME` (table
`[nbs_cli]`), overridden by `NBS_<NAME>` environment variables. The runner reads
the same settings.

```toml
[nbs_cli]
qs_addr = "tcp://localhost:60615"
zmq_addr = "localhost:5578"
tiled_uri = "http://localhost:8000"
tiled_api_key = "secret"
qs_user_group = "primary"
signal = "sc"              # summary signal and normalization keys (no default)
norm = "i0"
# allowed_plans = ["nbs_count", "move_sample"]
```

#### Agent log

Sessions, operator messages and the assistant's posts live in the nbs-agents
agent log (see "Agent log" above for where it is kept). nbs-cli writes
`add`, `remove`, `note`, `question` and `finalize` entries.

#### Web UI

`nbs-agents-web` serves the nbs-gui "Agents Log" and "Assistant" tabs as a
page on localhost, for watching and steering agents without the Qt GUI:

```bash
nbs-agents-web            # http://localhost:8765; --port, --config as for nbs-cli
```

It reads the same nbs-cli settings, and shows agent sessions with their
conversation, activity and queued block, beam status from the beam map, the
queue state and the runner heartbeat. From the page you can message a running
agent, request a stop, queue a new Claude agent, and ask the assistant. It
binds to 127.0.0.1 and only accepts writes from its own page. It needs
`fastapi` and `uvicorn` (the `assistant` extra).

Message text is Markdown with `$...$` and `$$...$$` math, written so it still
reads well as plain text. A figure is an image link to an attachment,
`![alt](att:ID)`, stored by `nbs_agents.assistant.attachments.AttachmentStore` (a
folder, `$NBS_ATTACHMENTS_DIR` or `data/attachments` under `$NBS_AGENTS_HOME`).
The page renders Markdown, math and figures (markdown-it, KaTeX and DOMPurify
from jsDelivr, falling back to plain text offline) and lists the shown
sessions' figures in a side panel. Plain views use
`nbs_agents.richtext.plain_text`, which turns figures into `[figure: alt]`.

The page needs a login token, as Jupyter does, so another user on the machine
cannot open it and act as you. The token lives in `config/token` under `$NBS_AGENTS_HOME`
(`$NBS_AGENTS_TOKEN_FILE`), mode 600 in a mode 700 folder, and is made on first
start; a file that is not yours or that others can read is refused.
`nbs-agents-web` prints a `http://localhost:8765/?token=...` link at start:
opening it sets a cookie, otherwise the page asks for the token. Scripts can
send `Authorization: Bearer <token>`. To change the token, delete the file and
restart nbs-agents-web. Programs on the machine itself (the runner, nbs-cli,
nbs-gui) do not use it.

## Tests

```bash
pixi run -e test test
```

The Qt tests need nbs-gui and are skipped without it.

## License

Public domain.
