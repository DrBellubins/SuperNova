# `nova.json` — one file that says what this machine's `sn` does

Before this, every knob was a flag, so "the configuration of this machine" existed only as shell
history. Two things were impossible because of that: starting the same server twice, and knowing which
image a bare `sn run` would load. `nova.json` is one file with one answer to both.

```
sn config init [--out F] [--force]   write one, with every option `sn` has, commented
sn config show [--all]               which file is in effect, and what it changes
sn config path                       the file a command would read (nothing if there is none)
```

Code: `Engine/crates/sn-core/src/config.rs` (schema, reader, template) and
`Engine/crates/sn-cli/src/config.rs` (the three commands). `Engine/crates/sn-core/src/paths.rs` is
where the model and home orders live.

## 1. Precedence — the same for every key

```
a flag on the command line   →   the environment variable the key names   →   nova.json   →   built-in default
```

A config value never overrides something typed for this invocation. So `sn serve --port 9099`,
`SN_MODEL=q4_k_m sn run` and a file that says otherwise each still do what they say, and the banner
says which one answered (`[from $SN_MODEL]`, `[from nova.json]`, `[from models/default]`).

Consequences that are deliberate:

* **`null` means "not set"** — the way to leave a key to the built-in default. Deleting the line does
  the same thing.
* **An unknown key is an error naming the key** (with a "did you mean" when it is a near miss, and the
  full key list after it). A typo in a config file that silently does nothing is the same failure class
  as a default that changed underneath someone.
* **A `model` that does not exist is an error**, not a fall-through to the default link — the file is
  the machine's stated intent, and the error prints every candidate it tried and every image it knows.
* **Generating the file changes nothing.** Every value is written as the binary's own default, and
  `model` as the image this machine resolves right now.

## 2. Which file, and which home

```
config   $SN_CONFIG (must exist if set)  →  ./nova.json  →  <repo>/nova.json (ancestor search)
home     $SN_HOME  →  nova.json "home"  →  <repo>/.sn-home  →  ~/.local/share/sensenova
model    --model M (path or name)  →  $SN_MODEL  →  nova.json "model"  →  <home>/models/default
```

`<repo>` is the nearest ancestor holding `Engine/Cargo.toml` (`paths::repo_root`); `.sn-home/models/`
is where `Tools/install-models.sh` registers `q4_k_m` / `q4ag-src` / `q4ag-double` and points
`default` at one of them. The repository therefore carries its own registrations and its own
configuration: nothing outside the tree has to exist for it to run, and a checkout that has neither
still works, resolving through its build directories and the XDG directory last.

Both files are gitignored (`.gitignore`): they hold absolute paths to *this* machine's model files,
so committing them would make the tree's history describe someone else's disk. `Tools/install-models.sh
--home <dir>` and `$SN_HOME` are there for a machine that wants one shared registration set instead.

## 3. `model` is a path

```json
"model": "/home/justin/Documents/Github/SuperNova/Engine/target/q4ag-src/SenseNova-Loop-9B-q4ag-src.gguf"
```

One line, absolute, either image — the source-native `q4_ag128` or the Q4_K_M release. That is the
whole of it. The names still work one level down (`$SN_MODEL=q4ag-src`,
`Tools/install-models.sh --default q4ag-src`) and are shorter to type when the point is "switch for
this one command"; the file exists so a *default* is a fact on disk rather than a habit in a shell.
`sn model` prints what any of the four rules resolved, and `sn info` prints the rules and their
answers.

## 4. Serving through the file

Every `sn serve` flag has a key (`Docs/serving.md`'s table is the flag half), and `sampling.*` are the
parameters a request that names no sampling fields runs with. Those defaults reach the sampler through
`sn_serve::Info::defaults` → `sampler::from_json_with`, i.e. the same parser a request body goes
through, so a request that *does* name `temperature` still decides its own. Left unset, the defaults
are greedy — the program every gate in this project is measured on — which is why adding this file
cannot change what a served model outputs.

The `debug` keys and `gpu.device` are the environment variables they name (`SN_GPU`, `SN_LOAD_TRACE`,
`SN_TRACE`, …). `sn-cli` sets them once at startup, before dispatch, only where the variable is unset;
the readers live deep in `sn-hip`, and this is what keeps a config file from having to reach into
every crate.

## 5. Gates

| what | result |
|---|---|
| `sn-core --lib` | 140 pass: 8 config (schema self-check, template round-trips, unknown key, wrong type, `null`, list joining, sampling defaults) + 3 model/home (config is an override; a config model that moved is an error; the home order is `env → config → repo → XDG`) + a repository-root test |
| `sn serve` / `sn-serve` tests | pass, with `Info.defaults` threaded through |
| `sn model` from the repo root and from `/tmp` | same answer, and `sn config path` names the file from both |
| precedence proven | file < `$SN_MODEL` < `--model`; a named-but-unmatched spec never reaches the default link |
| errors proven | `unknown key "modle"`, `"serve.port" must be a whole number`, `$SN_CONFIG = … is not a readable file`, `nova.json = /nope/moved.gguf (no such file…)` |
| clippy | clean on the new code (3 pre-existing `vec!` warnings in `gguf.rs` untouched) |

## 6. Follow-ups, not smoothed over

* The checkers (`Tools/model_path.py`, `model-path.sh`) ask `sn model`, so with `model` set to the
  q4_ag128 image they now measure that image. The frozen corpus under `Docs/golden/` was measured
  against Q4_K_M: re-reading it against the other image is the D2 re-freeze
  (`Docs/custom-quant-plan.md` §11), still waiting on gate G3. Run a gate against the release
  deliberately with `--model q4_k_m`.
* `sn config show` lists every key with its source; there is no `sn config set k=v` (editing the file
  is the interface, and a setter would have to decide where in the file to write a comment).
* A second file (per-host overrides merged over the repo's) is deliberately not supported: two files
  that can disagree is the thing this file exists to stop.
