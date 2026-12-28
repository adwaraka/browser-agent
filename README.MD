# Minimal Browser Agent

A small, framework-free browser agent for learning how they work. It drives headless Chromium with Playwright and uses a local Ollama model (default `hermes3:8b`) to decide what to do. The default task reads the top 10 Hacker News stories.

## How it works

The whole agent is one loop in `agent.py`:

1. **Observe:** Playwright turns the page into a text snapshot: title, visible text, and a numbered list of links, buttons and inputs (`[3] link "Title" -> https://...`).
2. **Decide:** the task, history and snapshot go to Ollama (`/api/chat`) with five tools: `goto`, `click`, `type`, `scroll`, `done`.
3. **Act:** the chosen tool runs in Playwright. Errors are fed back to the model as text.
4. Repeat until the model calls `done` or `MAX_STEPS` is reached.

Details that matter with small models:
- Only the latest snapshot stays in context; older ones are replaced with a stub.
- If the model writes its tool call as JSON text instead of a structured call, it is parsed from the text, and common aliases (e.g. `navigate` -> `goto`) are mapped.
- A repeated action 3 times in a row triggers a nudge.
- After `done`, each returned link is checked against the last snapshot, and a warning is printed for anything the model could not have seen.

## Files

```text
agent.py             # The agent loop
Dockerfile           # Python + Chromium (Playwright)
docker-compose.yml   # Service, host networking for Ollama
requirements.txt     # playwright, httpx
.env                 # Configuration
data/                # Output (results.json)
```

## Prerequisites

1. Docker and docker-compose.
2. Ollama running on the host, listening on all interfaces, with a model pulled:
   ```bash
   ollama pull hermes3:8b
   OLLAMA_HOST=0.0.0.0:11434 ollama serve
   ```

## Configuration (`.env`)

```env
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_MODEL=hermes3:8b
```

Optional:

| Variable | Default | Purpose |
|---|---|---|
| `NUM_CTX` | `16384` | Context window passed to Ollama |
| `MAX_STEPS` | `15` | Step limit before giving up |
| `MAX_RESULTS` | `10` | Number of stories the default task asks for; longer result lists are cut to this length, including with a custom `TASK` |
| `TASK` | Top `MAX_RESULTS` HN stories | Natural-language task for the agent |

`OLLAMA_HOST` is the plain server address, with no `/v1`.

## Run

```bash
docker-compose up --build
```

Each step prints the action the model chose and its result. The final answer is saved to `data/results.json` (`raw_result` is the model's output; `parsed` is the JSON if it was valid).

Without Compose:

```bash
docker run --rm --ipc=host \
  --add-host=host.docker.internal:host-gateway \
  --env-file .env -v "$(pwd)/data:/data" browser-agents
```

## Troubleshooting

- **Connection refused:** make sure Ollama listens on `0.0.0.0:11434` and `OLLAMA_HOST` uses `host.docker.internal`.
- **"no usable tool call" repeating:** the model is not following the tool format. Try a model with better tool calling (e.g. `qwen2.5:7b`, `llama3.1:8b`).
- **Hit `MAX_STEPS`:** the model is looping or lost. Read the per-step log, simplify the task, or use a larger model.
- **Chromium crashes:** keep `ipc: host` (or `--ipc=host`) to avoid the small default `/dev/shm`.
- **Grounding warnings:** the model returned something that was not in the page snapshot. Treat that output as unreliable.