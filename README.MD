# Minimal Browser Agent

A small, framework-free browser agent for learning how they work. It drives headless Chromium with Playwright and uses a local Ollama model (default `hermes3:8b`) to decide what to do. The default task reads the top 10 Hacker News stories.

## How it works

The whole agent is one loop in `agent.py`:

1. **Observe:** Playwright turns the page into a text snapshot: title, visible text, and a numbered list of links, buttons and inputs (`[3] link "Title" -> https://...`).
2. **Decide:** the task, history and snapshot go to Ollama (`/api/chat`) with five tools: `goto`, `click`, `type`, `scroll`, `done`.
3. **Act:** the chosen tool runs in Playwright. Errors are fed back to the model as text.
4. Repeat until the model calls `done` or `MAX_STEPS` is reached.

**Story lists work differently.** Small models are bad at copying out long headlines and URLs, so for tasks like "find the top 10 stories" the model only opens the page and picks which *group* of links holds the stories. The code groups links by their HTML markup, then takes the first N headlines and URLs straight from the page. Other tasks, including those asking for summaries, points or authors, use the loop above, and the model writes the answer.

Details that matter with small models:
- Only the latest snapshot stays in context; older ones are replaced with a stub.
- If the model writes its tool call as JSON text instead of a structured call, it is parsed from the text, and common aliases (e.g. `navigate` -> `goto`) are mapped.
- If a custom task's answer comes back as plain text without a usable `done` result, that text is used as the answer.
- A repeated action 3 times in a row triggers a nudge.
- Outside story lists, each returned link is checked against the last snapshot, and a warning is printed for anything the model could not have seen.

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
| `MAX_RESULTS` | `10` | Number of stories when the task doesn't give one |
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
./browse "Find the top 5 stories on https://lobste.rs"
./browse --open                                               # open the HTML page when finished
./browse --help
```

| Option | Purpose |
|---|---|
| `"task"` | What to do, in plain language. Overrides `TASK` |
| `--max-results N` | Optional cap on the number of items. Not needed if the task gives a number |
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

For a list of stories, give the number and the page:

```bash
./browse "Find the top 10 stories on https://arstechnica.com" --open
```

- "Top" means first in page order; stories aren't compared by score or date.
- If fewer stories are found than you asked for, the terminal and the HTML page say so.
- Stick to one site per run. Only the latest page stays in context, and links are checked against a single page.

Known limits:

- On pages with several story sections or unusual markup, such as The Verge, the wrong group may be picked or the order may not match the page.
- Only stories already on the page are found; it doesn't open further pages to reach the number you asked for.
- For other tasks, the model writes the answer itself, so check it.

Sites checked in December 2026 (the first four matched the site's own top 10; the others were checked by eye):

| Site | Notes |
|---|---|
| `https://news.ycombinator.com` | Default task |
| `https://lobste.rs` | Community tech links |
| `https://slashdot.org` | Community tech news |
| `https://arstechnica.com` | General tech news |
| `https://www.theverge.com/tech` | General tech news; less reliable, mixes page sections |
| `https://techcrunch.com/latest/` | Startups; many navigation links come before the headlines |
| `https://www.theregister.com` | Enterprise IT and security; long page |
| `https://www.infoq.com/news/` | Software engineering; event ads come first |

Product Hunt, BleepingComputer, Phoronix, TLDR and Reddit refused the headless browser.

## Troubleshooting

- **Model not found:** run `ollama pull` with the model name shown in the message.
- **"Can't reach Ollama":** make sure Ollama listens on `0.0.0.0:11434` and `OLLAMA_HOST` uses `host.docker.internal`.
- **"no usable tool call" repeating:** the model is not following the tool format. Try a model with better tool calling (e.g. `qwen2.5:7b`, `llama3.1:8b`).
- **Hit `MAX_STEPS`:** the model is looping or lost. Read the per-step log, simplify the task, or use a larger model.
- **Chromium crashes:** keep `ipc: host` (or `--ipc=host`) to avoid the small default `/dev/shm`.
- **Grounding warnings:** the model returned something that was not in the page snapshot. Treat that output as unreliable.