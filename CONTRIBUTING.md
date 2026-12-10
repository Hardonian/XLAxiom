# Contributing

Use Python 3.11–3.13 and `uv`. Keep a change focused and add tests that exercise real NumPy/JAX behavior where JAX is available.

Before opening a pull request, run:

```console
uv lock --check
uv sync --extra dev --frozen
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv build
uv run xlaxiom --version
```

Do not submit a synthetic-control observation as a compiler issue. A proposed upstream case needs a portable artifact, fresh-process reproduction, recorded device/version/configuration evidence, and a minimized predicate.


## Rust Workspace & Falsifier Exit Gate (v3.3.0+)

The workspace includes a 5-crate zero-dependency Rust compiler and ABI suite alongside the Python verification toolkit:

```console
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features
cargo test --locked --doc --workspace --all-features
./scripts/verify_falsifiers.sh
```
