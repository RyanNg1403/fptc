# fptc

Read the rules, submit entries and follow your scores in the [FPT Sovereign LLM Challenge](https://fptsovereignllm.github.io/). Unofficial.

### Install

Install [uv](https://docs.astral.sh/uv/), then:

```sh
uv tool install git+https://github.com/RyanNg1403/fptc
```

### Update

```sh
uv tool upgrade fptc
```

### Example · submit an entry

Log in once with the personal code from your email. It stays on your machine; anyone who has it can submit as you.

```sh
fptc auth login
fptc kit download
fptc submissions create my-entry --dry-run
fptc submissions create my-entry --wait
```

`my-entry` is a folder with `harness.json`, `REPORT.md` and, if you trained the model, `model.safetensors`. `--dry-run` checks it without uploading.

Use `fptc status` for your rank and deadline, `fptc leaderboard` for the scores, or `fptc docs show rules` for the rules. Add `--json` for scripts. Agents can start with `fptc commands --json`.
