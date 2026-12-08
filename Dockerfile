# Multi-stage hardened container for XLAxiom compiler forensics
# Stage 1: Rust workspace build stage
FROM rust:1.85-slim-bookworm AS rust-builder

WORKDIR /build

COPY Cargo.toml Cargo.lock ./
COPY crates/ ./crates/

RUN cargo build --release --locked \
    --bin xlaxiom-diff-fuzz \
    --bin xlaxiom-receipt-verify \
    --bin xlaxiom-bench-gate \
    --bin xlaxiom-compile

# Stage 2: Python wheel build stage
FROM python:3.12-slim-bookworm AS py-builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast, reproducible dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

# Build wheel distribution
RUN uv build --wheel --out-dir /dist

# Stage 3: Runtime stage (hardened minimal non-root container)
FROM python:3.12-slim-bookworm AS runner

LABEL org.opencontainers.image.title="XLAxiom" \
      org.opencontainers.image.description="Evidence-first differential testing and failure minimization for JAX and OpenXLA" \
      org.opencontainers.image.vendor="XLAxiom Contributors" \
      org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /app

# Create non-root user
RUN groupadd -g 10001 xlaxiom && \
    useradd -u 10001 -g xlaxiom -m -s /bin/bash xlaxiom

COPY --from=py-builder /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm -rf /tmp/*.whl

COPY --from=rust-builder /build/target/release/xlaxiom-diff-fuzz /usr/local/bin/xlaxiom-diff-fuzz
COPY --from=rust-builder /build/target/release/xlaxiom-receipt-verify /usr/local/bin/xlaxiom-receipt-verify
COPY --from=rust-builder /build/target/release/xlaxiom-bench-gate /usr/local/bin/xlaxiom-bench-gate
COPY --from=rust-builder /build/target/release/xlaxiom-compile /usr/local/bin/xlaxiom-compile

USER 10001:10001

ENTRYPOINT ["xlaxiom"]
CMD ["doctor"]

