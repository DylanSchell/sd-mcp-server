# Build stage
FROM --platform=linux/arm64 rust:1.88-slim AS build

# Needed for building some crates (ring, etc.) and for the final binary.
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only the manifests first so dependency layers cache.
COPY Cargo.toml Cargo.lock* ./
# Create a minimal src so `cargo build` can resolve deps without the real code.
RUN mkdir -p src && echo "fn main() {}" > src/main.rs && \
    cargo build --release || true
# Restore the real source (the placeholder build above cached deps).
RUN rm -rf src

COPY . .

# Rebuild with the real source, reusing cached deps.
RUN cargo build --release

# Runtime stage — a minimal image for the NAS.
FROM --platform=linux/arm64 debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=build /app/target/release/sd-mcp-server /usr/local/bin/sd-mcp-server

# Config and output volumes.
ENV SD_MCP_CONFIG=/data/config.yaml
VOLUME ["/data"]

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD wget -qO- http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["sd-mcp-server"]
