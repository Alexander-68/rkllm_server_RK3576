# RKLLM OpenAI-Compatible API Server

Lightweight C++ HTTP server for RKLLM models. It uses the local header-only
copies of `httplib.h` and `json.hpp`, initializes one RKLLM runtime globally,
and exposes OpenAI-style endpoints.

## Build

```bash
make
```

The Makefile compiles `server.cpp` and links against:

```bash
-lrkllmrt -lpthread
```

The RKLLM SDK header is read from `../rkllm_api_src/rkllm.h`.

## Run

```bash
./rkllm_server --host 0.0.0.0 --port 8080
```

By default, the server scans `../*.rkllm`, sorts the filenames, and initializes
RKLLM with the first available model. You can specify a model by filename or
path:

```bash
./rkllm_server --model Qwen3-4B-rk3576-w4a16_g128.rkllm
./rkllm_server --model ../Qwen3-4B-rk3576-w4a16_g128.rkllm
```

When `--model` is specified with a path, `GET /v1/models` scans the same folder
as that startup model. When `--model` is a bare filename, it is resolved from
`../` and model listing also uses `../`.

Options:

```text
--host HOST              Listen address, default 0.0.0.0
--port PORT              Listen port, default 8080
--model PATH_OR_FILENAME RKLLM model path or filename from ../
--max-new-tokens N       Maximum generated tokens, default 4096
--max-context-len N      RKLLM context length, default 16384 (16K)
```

If the 16K context default exceeds a model's converted context limit, startup
retries once with the lower limit reported by the RKLLM runtime.

Inference is protected by a global `std::mutex`, so concurrent HTTP requests do
not overlap inside the RKLLM runtime. The server also sends permissive CORS
headers and handles `OPTIONS` preflight requests so local browser pages can call
the API.

## Endpoints

### GET `/v1/models`

Scans the active model directory for files ending in `.rkllm` and returns an
OpenAI-style model list. The active model directory is `../` by default, or the
directory containing the model passed with `--model`.

```bash
curl http://127.0.0.1:8080/v1/models
```

Example response:

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen3-4B-rk3576-w4a16_g128.rkllm",
      "object": "model"
    }
  ]
}
```

### GET `/v1/current_model`

Returns the currently loaded model.

```bash
curl http://127.0.0.1:8080/v1/current_model
```

Example response:

```json
{
  "id": "Qwen3-4B-rk3576-w4a16_g128.rkllm",
  "object": "model",
  "path": "../Qwen3-4B-rk3576-w4a16_g128.rkllm",
  "model_dir": "..",
  "loaded": true
}
```

### POST `/v1/current_model`

Switches the loaded RKLLM model. The request can use a filename from the active
model directory or a direct path. The server unloads the current model before
loading the target model so larger models can reuse NPU memory. If target model
initialization fails, it makes a best-effort attempt to reload the previous
model and reports that in the error response.

```bash
curl http://127.0.0.1:8080/v1/current_model \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-4B-rk3576-w4a16_g128.rkllm"}'
```

### POST `/v1/chat/completions`

Accepts an OpenAI-style `messages` array and streams Server-Sent Events.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi."}],"stream":true}'
```

Stream chunks use this shape:

```text
data: {"choices":[{"delta":{"content":"..."},"index":0}]}

data: [DONE]
```

Supported message content:

- Plain string content: `"content": "Hello"`
- OpenAI-style text parts: `"content": [{"type": "text", "text": "Hello"}]`

Malformed JSON, missing `messages`, empty messages, and messages without text
content return HTTP 400 JSON errors.

## Web Chat

The repository includes a simple static web chat page that is useful as a
manual smoke test for the server, model listing, model switching, and streaming
chat.

Start the API server first:

```bash
./rkllm_server --host 0.0.0.0 --port 8080
```

Then open this file directly in a browser:

```text
web_chat/index.html
```

Basic use:

1. Keep the API base URL as `http://127.0.0.1:8080`, or change it if the server
   is running elsewhere.
2. Click `Connect` if it does not connect automatically.
3. Select a model from the dropdown.
4. Click `New chat` to switch the server to that model and clear the chat.
5. Send a message and watch the assistant response stream into the page.

The page calls:

- `GET /v1/models` to populate the dropdown.
- `GET /v1/current_model` to show the loaded model.
- `POST /v1/current_model` when starting a new chat with a selected model.
- `POST /v1/chat/completions` for streaming chat.

The browser console prints messages prefixed with `[RKLLM Chat]`, including
connection status, model-switch attempts, generation completion, and errors.
Because the server sends CORS headers, the page can be opened as a local
`file://` URL without a separate web server.

## Tests

Run the test suite:

```bash
python3 tests/test_server.py
```

The test runner:

- Builds the server with `make`.
- Starts `rkllm_server` on a free localhost port with `--max-new-tokens 1`.
- Tests `GET /v1/models`.
- Tests CORS preflight and response headers.
- Tests `GET /v1/current_model` and `POST /v1/current_model`.
- Tests that `--model /some/folder/model.rkllm` makes `/v1/models` scan
  `/some/folder`.
- Tests streaming `POST /v1/chat/completions` for string content and text-part content.
- Sends malformed JSON bodies.
- Sends malformed message/content shapes.
- Fuzzes invalid JSON and invalid-but-parseable JSON requests.
- Confirms the server remains responsive after bad requests.

The tests require at least one `../*.rkllm` model and a working RKLLM runtime
library available to the linker and loader.
