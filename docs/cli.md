# CLI command tiers

`xlaxiom --help` groups the top-level commands into three tiers. Tiers only affect
help output; every command keeps the same name, arguments, defaults and handler.

| Tier | Commands | Registration module |
| --- | --- | --- |
| Core | doctor, trace, triage, generate, run, diff, lint-checkpoint, quant-audit, ci-gate, snapshot, checkpoint-audit, compare, outcomes, minimize, reproduce, report, benchmark, hlo | `xlaxiom/commands/core.py` |
| Advanced | bisect, attest, environment, runtime, cache, stability, readiness, efficiency, historical, historical-study, historical-matrix, gradient, gradient-campaign, gradient-compare, campaign, property, relation, matrix, bundle, corpus, receipt, compile | `xlaxiom/commands/advanced.py` |
| Cloud & Hardware | gpu, colab, cloud, xla, bigquery, kms | `xlaxiom/commands/cloud.py` |

## Layout

- `xlaxiom/cli.py` keeps all `command_*` handlers, `parser()` and `main()`. The
  `xlaxiom = "xlaxiom.cli:main"` entry point and `python -m xlaxiom.cli` are unchanged,
  and `xlaxiom.cli.<name>` remains the place to patch handlers in tests.
- Each `xlaxiom/commands/<tier>.py` exposes `COMMANDS` and `register(subparsers)`, which
  adds that tier's argparse subcommands. Handlers are imported from `xlaxiom.cli` when
  `parser()` runs.

To add a command, write the handler in `cli.py` and register its parser in the
appropriate tier module.
