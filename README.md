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

- **MCP tools**:
  - `generate_image` — text-to-image (`POST /v1/images/generations`)
  - `edit_image` — image edit / img2img (`POST /v1/images/edits`)
  - `list_models` — list the image models this server can route to
  - `list_loras` — list the LoRAs a model can load, with ready-to-use paths
- **Model routing** by the `model` field in the request; llama-swap dispatches
  to the right sd.cpp instance. Aliases (e.g. `dall-e-3` → `qwen-image-2.1-turbo`)
  are resolved via config.
- **Native sd.cpp controls** via the `<sd_cpp_extra_args>{...}</sd_cpp_extra_args>`
  prompt extension: `steps`, `seed`, `cfg_scale`, `sampler`, `scheduler`,
  `negative_prompt`, `strength`, and `lora`.
- **LoRA discovery and defaults**: LoRAs come from the backend
  (`GET /sdapi/v1/loras`, cached per model), each model can declare
  `default_loras` that apply unless a call overrides them, and relative LoRA
  paths are rewritten to absolute so sd-server accepts them — see
  [LoRAs](#loras).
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
| `models[]` | Per-model: `name`, `aliases`, `supports_edit`, `default_size`, `default_format`, `native_defaults`, `description`, `lora_dir`, `default_loras` |
| `lora_cache_ttl_secs` | How long a discovered LoRA listing is cached per model (default 60; `0` disables caching) |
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

`lora` is `[{path, multiplier?, is_high_noise?}]`; see [LoRAs](#loras) for which
`path` values are valid and what happens when you omit it.

### `edit_image`

Same as above, plus:

| Arg | Type | Notes |
| --- | --- | --- |
| `image` | string (required) | Source image: an http(s) URL or a data URI |
| `mask` | string | Optional inpainting mask (http(s) URL or data URI) |
| `strength` | number | Denoising strength (0 = keep, 1 = full regen) |

Only models with `supports_edit: true` accept `edit_image`.

### `list_loras`

| Arg | Type | Notes |
| --- | --- | --- |
| `model` | string | Model name or alias; defaults to `default_model` |
| `refresh` | boolean | Skip the cache and re-query the backend (default `false`) |

Reports each adapter's display name and the exact `path` to send, plus which
LoRAs this model applies by default. A model llama-swap does not route (404
`no router for requested model`) is reported as a discovery failure next to the
configured defaults rather than as a tool error.

## LoRAs

sd.cpp accepts LoRAs only as structured fields — `<lora:name>` prompt tags are
not parsed, and a top-level `lora` field on the OpenAI endpoints is **silently
ignored**. They must travel inside `sd_cpp_extra_args`, which is where this
server puts them (`lora[].path`, `lora[].multiplier`, `lora[].is_high_noise`).

Two behaviours of a LoRA directory behind llama-swap are worth knowing:

1. **Discovery is a separate endpoint.** Only `GET /sdapi/v1/loras?model=<id>`
   is proxied for sd.cpp models (`/sdapi/v1/samplers`, `/sdcpp/v1/*` and
   friends are not). llama-swap routes it like an inference request, so a model
   that is not resident is loaded to answer — which is why `list_loras` is its
   own tool with a TTL cache instead of part of `tools/list` or `list_models`.
2. **Reported paths are not directly usable.** `/sdapi/v1/loras` returns paths
   relative to the backend's `--lora-model-dir`, but at request time sd-server
   resolves relative paths against its own working directory and rejects ones
   it cannot reach:

   ```
   HTTP 500 {"error":"file model read denied for 'style.safetensors'"}
   ```

   Absolute paths are accepted, so set `lora_dir` per model and this server
   absolutizes every path it sends — discovered or configured. `list_loras`
   prints the absolute form so clients can copy it verbatim.

Precedence: omit `lora` and the model's `default_loras` apply; supply a
non-empty `lora` array and it **replaces** them; send `lora: []` for none.

## Testing

```bash
cargo test
```

The integration tests spin up a mock OpenAI-compatible backend and drive the
full MCP flow over streamable HTTP, covering `initialize`, `tools/list`,
`generate_image`, `edit_image`, `list_models`, `list_loras` (including the
TTL cache and `refresh`), LoRA defaults and their replacement by an explicit
`lora` argument, and the non-edit-model guard — without needing a live
llama-swap.

## License

MIT

## Links

[![M8ven Score](https://m8ven.ai/badge/mcp/dylanschell-sd-mcp-server-psm2t3?v=c48961be6c2c22968a0678559e9cb9f6)](https://m8ven.ai/mcp/dylanschell-sd-mcp-server-psm2t3?s=readme)
