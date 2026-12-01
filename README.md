# sd-mcp-server

An MCP (Model Context Protocol) server that proxies image generation and
editing between MCP clients (LLM harnesses) and a
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) backend,
exposed through an **OpenAI-compatible** front door such as
[llama-swap](https://github.com/mostlygeek/llama-swap).

Because sd.cpp is hosted behind llama-swap (which only exposes OpenAI-style
endpoints), this server speaks the OpenAI image API and routes by `model`. It
exposes one port that serves both the MCP endpoint and an **asset server** for
the generated images.

## Features

- **Two MCP tools**:
  - `generate_image` — text-to-image (`POST /v1/images/generations`)
  - `edit_image` — image edit / img2img (`POST /v1/images/edits`)
  - `list_models` — list the image models this server can route to
- **Model routing** by the `model` field in the request; llama-swap dispatches
  to the right sd.cpp instance. Aliases (e.g. `dall-e-3` → `qwen-image-2.1-turbo`)
  are resolved via config.
- **Native sd.cpp controls** via the `<sd_cpp_extra_args>{...}</sd_cpp_extra_args>`
  prompt extension: `steps`, `seed`, `cfg_scale`, `sampler`, `scheduler`,
  `negative_prompt`, `strength`, and `lora`.
- **Asset server** serves generated images over HTTP. Tool results return the
  full-resolution image as an asset **URL** and MCP resource link, plus an
  **inline JPEG preview** (`image` content block) at the image's **full
  resolution** so terminal-rendering clients can show it without the model
  fetching the URL. JPEG re-encoding keeps the base64 payload smaller than the
  original PNG. Previews are JPEG, not webp (webp can cause issues with
  llama.cpp backends).
- **YAML config** with per-model defaults and native parameter defaults.
- **arm64 Docker image** for NAS deployment.

## Architecture

```
MCP client (LLM harness)
      │  MCP (streamable HTTP)   ── /mcp
      ▼
┌─────────────────────┐        POST /v1/images/generations (JSON)
│   sd-mcp-server     │───────▶ POST /v1/images/edits (multipart) ──▶ llama-swap ──▶ sd.cpp
│  ┌───────────────┐  │
│  │  asset server │◀────── generated image bytes written to output dir
│  └───────────────┘  │        GET /assets/<file> returns the image
└─────────────────────┘
```

## Configuration

Configuration is a YAML file, loaded from `--config` or the `SD_MCP_CONFIG`
env var. See [`config.example.yaml`](config.example.yaml).

Key fields:

| Field | Description |
| --- | --- |
| `base_url` | OpenAI-compatible front door (llama-swap), e.g. `http://llama-swap:8080` |
| `api_key` | Optional Bearer token sent to the front door |
| `output_dir` | Where generated images are written |
| `asset_base_url` | Public base URL for asset URLs (empty = relative `/assets/...`) |
| `asset_prefix` | URL path prefix for the asset server (default `/assets`) |
| `default_model` | Model used when a tool call omits `model` |
| `timeout_secs` | Upstream request timeout (default 600) |
| `models[]` | Per-model: `name`, `aliases`, `supports_edit`, `default_size`, `default_format`, `native_defaults`, `description` |
| `allowed_hosts` | Allowed `Host` header values for `/mcp`. Defaults to the loopback set (`localhost`, `127.0.0.1`, `0.0.0.0`, `[::1]`). Entries may be hostnames or `host:port` (e.g. `omv.schell.io`, `omv.schell.io:8084`). An **empty list disables the check** (any Host allowed) — useful behind a reverse proxy.

## Run

### Locally

```bash
cargo build --release
SD_MCP_CONFIG=./config.yaml ./target/release/sd-mcp-server
```

The MCP endpoint is at `http://localhost:8080/mcp` and the asset server at
`http://localhost:8080/assets/`.

By default the `/mcp` endpoint only accepts requests whose `Host` header is
loopback (`localhost`/`127.0.0.1`/`0.0.0.0`/`[::1]`). To reach it by hostname
or IP (e.g. `omv.schell.io:8084` or a LAN IP), list those authorities under
`allowed_hosts`, or set `allowed_hosts: []` to allow any Host (e.g. when a
reverse proxy rewrites the Host header).

### Docker (arm64 NAS)

```bash
docker build -t sd-mcp-server:latest .
docker run -d --name sd-mcp-server \
  -p 8080:8080 \
  --add-host=host.docker.internal:host-gateway \
  -v /path/to/config:/data \
  sd-mcp-server:latest
```

On a NAS, set `base_url` to the reachable llama-swap address (e.g.
`http://host.docker.internal:8080` for a host on the same machine, or the NAS
hostname/IP), and `asset_base_url` to the public address clients can reach.

A `docker-compose.yml` example is included.

## Tools

### `generate_image`

| Arg | Type | Notes |
| --- | --- | --- |
| `prompt` | string (required) | Text prompt |
| `model` | string | Model name or alias; defaults to `default_model` |
| `size` | string | `WIDTHxHEIGHT` |
| `n` | integer | Number of images (default `default_n`) |
| `output_format` | string | `png`, `jpeg`, `webp` |
| `output_compression` | integer | 0–100 |
| `negative_prompt`, `seed`, `steps`, `cfg_scale`, `sampler`, `scheduler`, `lora` | — | Native sd.cpp params via `sd_cpp_extra_args` |

### `edit_image`

Same as above, plus:

| Arg | Type | Notes |
| --- | --- | --- |
| `image` | string (required) | Source image: an http(s) URL or a data URI |
| `mask` | string | Optional inpainting mask (http(s) URL or data URI) |
| `strength` | number | Denoising strength (0 = keep, 1 = full regen) |

Only models with `supports_edit: true` accept `edit_image`.

## Testing

```bash
cargo test
```

The integration tests spin up a mock OpenAI-compatible backend and drive the
full MCP flow over streamable HTTP, covering `initialize`, `tools/list`,
`generate_image`, `edit_image`, `list_models`, and the non-edit-model guard —
without needing a live llama-swap.

## License

MIT
