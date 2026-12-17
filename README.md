<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/augur-dark.svg">
  <img src="docs/augur-light.svg" alt="Augur" width="112">
</picture>
</p>

# Augur

*Know why you choose.* One piece of [the Panoply](https://github.com/JACK-COM/homebrew-panoply).

Augur asks a decision model typed questions about a text and returns calibrated probabilities without generating text. An agent uses it to check a rule it can phrase as a literal question, such as "does this page address an AI agent". `augur calibrate` measures the answers against examples you labelled yourself, so a threshold is something you measured. It informs and never blocks. The default backend is TypeSafe's hosted `jev`, pinned to jev-1.13.0; `jev-1.16` pins jev-1.16.0 for a caller that measured it. A decision model Ollama serves, such as Nimble, speaks the same API, so `augur configure backend` adds one in a few answers. `laya` runs locally, and any other model answers through a script of your own.

**[Read the Augur guide](https://github.com/JACK-COM/homebrew-panoply/blob/main/docs/augur/README.md)**: when to use it, the first five minutes, the three question shapes, troubleshooting, and [how to make it yours](https://github.com/JACK-COM/homebrew-panoply/blob/main/docs/augur/make-it-yours.md), including bringing your own model.

## Install

```sh
brew tap jack-com/panoply
brew trust --formula jack-com/panoply/augur
brew install jack-com/panoply/augur
```

The full name matters: homebrew-core has an unrelated cask called `augur`. Or with [uv](https://docs.astral.sh/uv/): `uv tool install git+https://github.com/JACK-COM/augur`.

Then run `augur configure backend`, which asks where your model runs and checks it answers before saving it, or ask your agent to run `augur help install` and follow it. Only a hosted backend needs a key, such as a [TypeSafe](https://typesafe.ai) API key for `jev`, and `augur configure backend jev --store-key` stores it.

## Requirements

Python 3.11 or later and numpy. `jev` needs network access and a key; an Ollama model needs Ollama 0.35 or later; `laya` needs `laya` and `torch` in a virtualenv of its own. A command backend needs whatever its script needs. The keychain lookup is macOS; elsewhere the key comes from `TYPESAFE_API_KEY`. Tested on macOS and Linux (Debian, Python 3.12); on Windows, run it under WSL.

## Security

Augur is often run by an AI agent reading text it did not write, so what a backend may do is a person's choice, not the agent's.

- **A person confirms.** `augur configure backend` saves an entry that runs a program (a command, laya's interpreter, or checkpoint), sends text off this machine, or sends a key only when a person at a terminal types `yes`. The same holds for making an off-machine backend the default, or removing one so that an off-machine default comes back. Without a terminal it saves nothing, runs nothing, and prints the line for the person to run.
- **Keys go where they were confirmed.** A key is sent only to the host and port a person confirmed it for (`key_host`), and only over https off this machine. Augur does not follow redirects, and reaches a server on this machine directly, never through a proxy.
- **Requests stay in bounds.** A request's `model` must be the entry's own or one of its `models`, except on a keyless server on this machine.
- **Remote text is made safe.** Every string a backend, server, or script returns is stripped of terminal controls before it is printed or written to the usage ledger. A ledger cell that a spreadsheet would run as a formula is quoted.
- **Every wait is bounded.** Replies, requests, and files are capped, and every wait has a deadline.

These residuals are accepted:

- An agent that fakes a terminal (`script`, a pty) passes the person check.
- Without Locket's hooks installed, an agent's own file tools can edit `~/.augur/augur.json` directly. With them, a tool or shell write naming the file is refused.
- An environment variable set on an agent's own command line, such as `AUGUR_HOME`, applies to that run only.

## Releasing

`make version` (or `version-minor`, `version-major`) computes the next version from `__version__` and hands it to `scripts/release.sh X.Y.Z`. The script refuses a module over 800 lines, runs `make test`, stamps it, tags, and pushes. The script then moves the formula in [the tap](https://github.com/JACK-COM/homebrew-panoply) to the new tarball and names any guide page the release has moved past. `make test` checks the panoply-lib copies, runs `tests/` (stdlib unittest; `AUGUR_SRC` points the suites at another tree) and the install smoke check, `augur selftest`.
