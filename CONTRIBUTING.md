# Contributing to OpenLLMetry

Thanks for taking the time to contribute! 😃 🚀

Please refer to our [Contributing Guide](https://traceloop.com/docs/openllmetry/contributing/overview) for instructions on how to contribute.

## Local Testing and Linting in this Repo

A few steps to set up this repo locally.

Run the following at the repo root to install the Node.js dependencies with npm.
```shell
npm ci
```

On Windows, if PowerShell reports that `npm.ps1` or `npx.ps1` cannot be loaded
because running scripts is disabled, use `npm.cmd` and `npx.cmd` instead. For
example:

```powershell
npm.cmd ci
npx.cmd nx run opentelemetry-instrumentation-openai:test
```

Make sure `uv` is installed for python packages managed by `uv`.

`npm ci` installs the Node.js dependencies only. Before running a package's
lint or test target on a fresh checkout, run its `install` target so that the
Python test dependencies are installed:

On Linux, set `export UV_LINK_MODE=copy` before installing. uv hardlinks packages
from its cache there, and nltk>=3.10 (pulled in by llama-index, e.g. in the
llamaindex instrumentation and the sample app) refuses to read hardlinked data files.

Generally, for setting up and testing an individual package, run the following from repo root.

```shell
npx nx run opentelemetry-instrumentation-openai:install
npx nx run opentelemetry-instrumentation-openai:lint
npx nx run opentelemetry-instrumentation-openai:test
```

Or you can run the following to automatically set up all affected packages.
`sample-app` is excluded from install and test because it downloads several GB of CUDA wheels on Linux.
```shell
npx nx affected -t install --exclude='sample-app'
npx nx affected -t lint
npx nx affected -t test --exclude='sample-app'
```

At the package directory, you can run `nx` without specifying the package.
```shell
cd packages/opentelemetry-instrumentation-openai
npx nx install
npx nx lint
npx nx test
```
