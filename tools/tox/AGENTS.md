# SDK lanes (tox)

A package with a `tox.ini` tests its instrumentation against several SDK versions. Each version is a lane, which is one tox env. Every lane syncs the package's locked env from `uv.lock`, then installs its own SDK over it. `uv.lock` and the `install` target are not involved.

| Lane | SDK | Runs in |
|---|---|---|
| `locked` | the version in `uv.lock` | PR CI on 3.11, 3.12 and 3.13; weekly |
| `compat-v<major>` | the lane's `SDK_PIN` | PR CI on 3.11; weekly on all three |
| `compat-min` | the oldest supported version, on a small set of tests | PR CI on 3.11; weekly on all three |
| `canary-latest` | the newest release that is at least 7 days old | weekly on all three, or by hand |

- **PR CI** picks lanes with `TOX_LABELS`: `main` (the label in `tox.ini`) means only `locked`, empty means all of `env_list`.
- **The weekly run** is `.github/workflows/sdk-compat-weekly.yml`. It covers every package that has a `tox.ini`, with separate jobs for the supported lanes and the canary. If a job fails, it opens an issue, or comments on the open one.
- **This directory** holds the one locked env that runs tox for the whole repo. It pins tox, tox-uv and the uv binary that builds every lane. Change those versions here, never in a `project.json`.
- **`pytest_plugin/sdk_lane.py`** prints the SDK version each lane runs. It fails a compat lane whose SDK doesn't match `SDK_PIN`, and a canary that isn't on the newest release.

## Run lanes

Run these from the package directory:

```bash
uv run --project ../../tools/tox --locked tox p                                        # every lane in env_list
uv run --project ../../tools/tox --locked tox -e compat-v1                             # one lane
uv run --project ../../tools/tox --locked tox -e compat-v1 -- tests/test_x.py -k name  # some of its tests
UV_PYTHON=3.13 uv run --project ../../tools/tox --locked tox -e canary-latest          # reproduce a weekly failure
uv run python -m pytest tests/test_x.py -k name                                        # no tox: quickest while coding
```

- **Always put a path after `--`.** Those arguments replace the lane's default test path, so without one `compat-min` collects the whole suite.
- **Use `python -m pytest`, never bare `pytest`.** Bare `pytest` can run on another env's SDK.
- **Use one Python version at a time per checkout.** Packages share `tools/tox/.venv`, and uv rebuilds it when `UV_PYTHON` changes.
- **Record cassettes one lane at a time** (`-e <lane> -- tests/test_x.py --record-mode=once`), never with `tox p`. Lanes on the same SDK line can share a cassette directory, so parallel lanes would write the same files.

## Add a compat lane

1. Add the env name to `env_list`.
2. Add one line under `set_env`, e.g. `v1: SDK_PIN = together==1.6.0`. If an old SDK breaks with a locked dependency, pin that too: `min: SDK_PIN = openai==1.31.1 httpx<0.28`.
3. If the pin was released after the `compat: UV_EXCLUDE_NEWER` date, move that date forward.

Don't put a hyphen inside the version part of a lane name. tox would read `compat-v0-min` as both `v0` and `min` and apply the settings of both.

## Copy the setup to another package

1. Copy `tox.ini` from `packages/opentelemetry-instrumentation-together`, and the whole `test` target from its `project.json`. The target's `inputs` make the package affected in CI when this directory changes.
2. In `tox.ini`, change `SDK_NAME`, the lanes and their `SDK_PIN` lines, `compat: UV_EXCLUDE_NEWER`, the API keys in `pass_env` and the `compat-min` test path. `SDK_NAME` can hold several names and extras: `openai[datalib]`, or `langchain langchain-core`.
3. Check that the package has a `test` dependency group.
4. **Make sure the tests don't share files.** `tox p` runs all lanes at the same time in the package directory, so a database or output file at a fixed path makes them fail. Use a temporary directory, as in `packages/opentelemetry-instrumentation-chromadb/tests/test_query.py`. If you can't, make the lanes run in order with `depends` under `[testenv]`:

   ```ini
   depends =
       compat-v1: locked
       compat-min: locked, compat-v1
   ```

5. Run `tox p` and `tox -e canary-latest`, and check the `SDK lane ...` line of each lane.

## When a lane can't install its SDK

`uv pip install` also applies the package's `[tool.uv]` constraints and overrides.

- **Compat lane:** if a security floor there makes an old pin unsolvable, add `--no-config` to that lane's install only.
- **Canary:** if a constraint conflicts with the newest SDK, uv installs an older one without an error, and `sdk_lane.py` then fails the lane. Update the constraint, or add an override as together does for `filelock`.

Don't remove the canary's 7-day limit (`canary: UV_EXCLUDE_NEWER`), in CI or locally. Hijacked releases are usually pulled within days.
