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
- If a custom task's answer comes back as plain text without a usable `done` result, that text is used as the answer.
- A repeated action 3 times in a row triggers a nudge.
- Each returned link is checked against the last snapshot, and a warning is printed for anything the model could not have seen.

## Files

```text
browse               # Command-line wrapper
agent.py             # The agent loop and HTML output
Dockerfile           # Python + Chromium (Playwright)
docker-compose.yml   # Service, host networking for Ollama
requirements.txt     # playwright, httpx
.env                 # Configuration
data/                # Output (results.html, results.json)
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
| `MAX_RESULTS` | `10` | Number of stories the default task asks for. For a custom `TASK`, it only trims longer lists |
| `TASK` | Top `MAX_RESULTS` HN stories | Natural-language task for the agent |

`OLLAMA_HOST` is the plain server address, with no `/v1`.

## Run

**Ollama must be running first**, with the model pulled (see [Prerequisites](#prerequisites)). To check:

```bash
curl http://localhost:11434/api/tags   # should list hermes3:8b
```

The agent also checks this at startup and tells you what to fix. Then:

```bash
./browse                                                      # default task: top Hacker News stories
./browse "Find the top 5 stories on https://lobste.rs" --max-results 5
./browse --open                                               # open the HTML page when finished
./browse --help
```

| Option | Purpose |
|---|---|
| `"task"` | What to do, in plain language. Overrides `TASK` |
| `--max-results N` | Most items to keep. Overrides `MAX_RESULTS` |
| `--max-steps N` | Step limit. Overrides `MAX_STEPS` |
| `--open` | Open `data/results.html` when the run succeeds |

`./browse` rebuilds the image when the code changes, then runs the agent in Docker. The first build takes a while because it downloads Chromium. `docker-compose up --build` still works and uses the settings in `.env`.

Each step prints the action the model chose and its result. The final answer is printed and saved to:

- `data/results.html`: a readable page with clickable links.
- `data/results.json`: `raw_result` is the model's output; `parsed` is the structured result, or `null` if the answer was only text.

Each run overwrites the previous results.

The exit code is 0 if the model gave an answer and 1 if it did not.

Without Compose:

```bash
docker run --rm --ipc=host \
  --add-host=host.docker.internal:host-gateway \
  --env-file .env -v "$(pwd)/data:/data" browser-agents "your task"
```

## Writing tasks

The task goes to the model as written; no code interprets phrases like "top 5". Being specific helps:

```bash
./browse "Go to https://arstechnica.com and list the first 5 news stories in page order, using each story's own headline link" --max-results 5 --open
```

- **Put the number you want in the task.** `--max-results` (default 10) only trims extra items and isn't sent to the model for custom tasks. Raise it only when you ask for more than 10:
  ```bash
  ./browse "Find the top 15 stories on https://slashdot.org" --max-results 15
  ```
- On sites with discussion pages, such as Lobsters, add "use each story's title link, not its comments link".
- Stick to one site per run. Only the latest page stays in context, and links are checked against a single page.

Known limits, mostly from using a small model:

- It may return fewer stories than you asked for, or pick different ones or a different order from the page. Nothing checks that they are really the "top" stories.
- It may choose a comments page instead of the article.
- Its answer format varies. The code turns common formats into a list and looks up missing links on the page by headline; anything else is shown as text.

A different model may do better; set `OLLAMA_MODEL` in `.env`.

Sites checked in December 2026 (page loading only, except Hacker News, Lobsters and Slashdot, which were run end to end):

| Site | Notes |
|---|---|
| `https://news.ycombinator.com` | Default task |
| `https://lobste.rs` | Community tech links |
| `https://slashdot.org` | Community tech news |
| `https://arstechnica.com` | General tech news |
| `https://www.theverge.com/tech` | General tech news |
| `https://techcrunch.com/latest/` | Startups; many navigation links come before the headlines |
| `https://www.theregister.com` | Enterprise IT and security; long page |
| `https://www.wired.com/category/business/` | Business of tech |
| `https://www.infoq.com/news/` | Software engineering; event ads come first |
| `https://huggingface.co/papers` | AI research papers |

Product Hunt, BleepingComputer, Phoronix, TLDR and Reddit refused the headless browser.

## Troubleshooting

- **Model not found:** run `ollama pull` with the model name shown in the message.
- **"Can't reach Ollama":** make sure Ollama listens on `0.0.0.0:11434` and `OLLAMA_HOST` uses `host.docker.internal`.
- **"no usable tool call" repeating:** the model is not following the tool format. Try a model with better tool calling (e.g. `qwen2.5:7b`, `llama3.1:8b`).
- **Hit `MAX_STEPS`:** the model is looping or lost. Read the per-step log, simplify the task, or use a larger model.
- **Chromium crashes:** keep `ipc: host` (or `--ipc=host`) to avoid the small default `/dev/shm`.
- **Grounding warnings:** the model returned something that was not in the page snapshot. Treat that output as unreliable.