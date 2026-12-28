"""Minimal browser agent: observe -> decide -> act, in a loop.

Observe: turn the live page into a short text snapshot (numbered interactive elements).
Decide:  send task + history + snapshot to the LLM (Ollama native tool calling).
Act:     execute the one tool call it returned with Playwright.
"""
import argparse
import asyncio
import json
import os
import re
import sys
from html import escape

import httpx
from playwright.async_api import Page, async_playwright

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434").rstrip("/")
MODEL = os.getenv("OLLAMA_MODEL", "hermes3:8b")
NUM_CTX = int(os.getenv("NUM_CTX", "16384"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "15"))
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "10"))

DATA_DIR = "/data"
MAX_HREF = 300  # longest URL shown in a snapshot; the link check compares up to this length

DEFAULT_TASK = (
    "Go to https://news.ycombinator.com and find the top {n} stories in order. "
    "Then call done with a JSON array of {n} objects, each with the keys "
    '"headline" and "link". Use each story\'s own title link, not its comments link.'
)
# Added to custom tasks so the answer can be parsed and rendered. It leaves out max_results,
# which could contradict a number in the task ("top 5" vs "at most 10").
FORMAT_HINT = (
    "If the answer is a list of stories or pages, call done with a JSON array of objects, each with the keys "
    '"headline" and "link", where link is the full URL shown in the snapshot. Otherwise call done with plain text.'
)

SYSTEM_PROMPT = (
    "You are a browser agent. Each turn you see a text snapshot of the current page: "
    "its title, some visible text, and a numbered list of interactive elements. "
    "Call exactly ONE tool per turn. Only use information that appears in the snapshot; "
    "never invent titles or URLs. When the task is complete, call done with the final answer."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "goto",
            "description": "Navigate to a URL.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click the element with the given id from the snapshot.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type",
            "description": "Type text into the input with the given id. Optionally press Enter.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                    "submit": {"type": "boolean"},
                },
                "required": ["id", "text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the page down by one screen.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Finish the task and return the final answer as a string.",
            "parameters": {
                "type": "object",
                "properties": {"result": {"type": "string"}},
                "required": ["result"],
            },
        },
    },
]

# Runs inside the page. Tags visible interactive elements with data-agent-id so
# later actions can target them by number.
SNAPSHOT_JS = """
() => {
  document.querySelectorAll('[data-agent-id]').forEach(e => e.removeAttribute('data-agent-id'));
  const sel = 'a[href], button, input, textarea, select, [role=button]';
  const out = [];
  let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || st.visibility === 'hidden' || st.display === 'none') continue;
    n++;
    el.setAttribute('data-agent-id', n);
    const tag = el.tagName.toLowerCase();
    const label = (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || '')
      .trim().replace(/\\s+/g, ' ').slice(0, 160);
    out.push({id: n, tag, type: el.type || '', label, href: tag === 'a' ? el.href : ''});
    if (n >= 150) break;
  }
  return {title: document.title, text: document.body.innerText.slice(0, 1000), elements: out};
}
"""


async def observe(page: Page) -> str:
    """Observe: page -> compact text the model can read."""
    snap = await page.evaluate(SNAPSHOT_JS)
    lines = [f"URL: {page.url}", f"Title: {snap['title']}", "", "Visible text (start):", snap["text"], "", "Elements:"]
    for el in snap["elements"]:
        if el["tag"] == "a":
            lines.append(f'[{el["id"]}] link "{el["label"]}" -> {el["href"][:MAX_HREF]}')
        elif el["tag"] in ("input", "textarea", "select"):
            lines.append(f'[{el["id"]}] {el["tag"]}({el["type"]}) "{el["label"]}"')
        else:
            lines.append(f'[{el["id"]}] button "{el["label"]}"')
    return "\n".join(lines)


async def act(page: Page, name: str, args: dict) -> str:
    """Act: run one tool call. Errors are returned as text so the model can recover."""
    try:
        if name == "goto":
            await page.goto(args["url"], wait_until="domcontentloaded", timeout=30000)
        elif name == "click":
            await page.click(f'[data-agent-id="{args["id"]}"]', timeout=5000)
            await page.wait_for_timeout(1000)
        elif name == "type":
            target = page.locator(f'[data-agent-id="{args["id"]}"]')
            await target.fill(args["text"], timeout=5000)
            if args.get("submit"):
                await target.press("Enter")
                await page.wait_for_timeout(1000)
        elif name == "scroll":
            await page.mouse.wheel(0, 800)
            await page.wait_for_timeout(500)
        else:
            return f"Unknown tool: {name}"
        return f"OK: {name} {json.dumps(args)}"
    except Exception as e:  # noqa: BLE001 - feed any failure back to the model
        return f"ERROR running {name} {json.dumps(args)}: {str(e)[:200]}"


def check_ollama() -> None:
    """Exit with a clear message if Ollama is unreachable or the model is not pulled."""
    try:
        r = httpx.post(f"{OLLAMA_HOST}/api/show", json={"model": MODEL}, timeout=10)
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        sys.exit(
            f"Can't reach Ollama at {OLLAMA_HOST} ({type(e).__name__}).\n"
            "Start it with: OLLAMA_HOST=0.0.0.0:11434 ollama serve\n"
            "If it is already running, check OLLAMA_HOST in .env."
        )
    if r.status_code == 404:
        sys.exit(f"Ollama is running, but model {MODEL!r} was not found.\nRun: ollama pull {MODEL}")
    if r.is_error:
        sys.exit(f"Ollama at {OLLAMA_HOST} returned HTTP {r.status_code}: {r.text[:200]}")


async def decide(client: httpx.AsyncClient, messages: list[dict]) -> dict:
    """Decide: ask the model for its next message (hopefully containing a tool call)."""
    r = await client.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": NUM_CTX},
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]


VALID_TOOLS = [t["function"]["name"] for t in TOOLS]
ALIASES = {
    "navigate": "goto",
    "go_to": "goto",
    "open": "goto",
    "visit": "goto",
    "open_url": "goto",
    "finish": "done",
    "final_answer": "done",
}


def extract_tool_call(msg: dict) -> tuple[str, dict] | None:
    """Get (name, args) from the model's reply.

    Proper path: Ollama parsed it into msg["tool_calls"].
    Fallback: small models often write the call as JSON text in msg["content"]
    (sometimes wrapped in <tool_call> tags or a code fence), so parse that too.
    """
    calls = msg.get("tool_calls") or []
    if calls:
        fn = calls[0]["function"]
        name, args = fn.get("name"), fn.get("arguments") or {}
    else:
        text = (msg.get("content") or "").strip()
        text = re.sub(r"</?tool_call>", "", text)
        text = re.sub(r"```(?:json)?", "", text)
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        # Also accept the form: goto {"url": "..."}
        prefix = text[: m.start()].strip().lower()
        if prefix in VALID_TOOLS or prefix in ALIASES:
            name, args = prefix, obj
        else:
            name = obj.get("name")
            args = obj.get("arguments") or obj.get("parameters") or {}

    if not name:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    lowered = str(name).lower()
    return ALIASES.get(lowered, lowered), args if isinstance(args, dict) else {}


def shrink_old_observations(messages: list[dict]) -> None:
    """Keep only the latest snapshot in context; older ones just keep the action result."""
    for m in messages:
        if m["role"] == "tool" and "\n\n--- PAGE ---\n" in m["content"]:
            m["content"] = m["content"].split("\n\n--- PAGE ---\n")[0] + " [old snapshot omitted]"


async def main(custom_task: str | None, max_results: int, max_steps: int) -> bool:
    """Run the agent loop. Returns True if the model produced an answer."""
    is_default = not custom_task
    task = custom_task or DEFAULT_TASK.format(n=max_results)
    prompt = task if is_default else f"{task}\n{FORMAT_HINT}"
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {prompt}\n\nThe browser is currently on a blank page, so start with goto."},
    ]
    recent: list[str] = []
    result = None
    last_snapshot = ""
    # Small models sometimes write the answer as plain text instead of calling done.
    # Keep the first such reply (and the page it came from) in case done never has a result.
    text_answer = None
    text_snapshot = ""

    async with async_playwright() as pw, httpx.AsyncClient() as client:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            for step in range(1, max_steps + 1):
                msg = await decide(client, messages)
                messages.append(msg)
                call = extract_tool_call(msg)
                if call is None and text_answer and (msg.get("content") or "").strip().lower() == "done":
                    call = ("done", {})
                if call is None:
                    print(f"[{step}] no usable tool call: {msg.get('content', '')[:200]!r}")
                    content = (msg.get("content") or "").strip()
                    if not is_default and last_snapshot and content and text_answer is None:
                        text_answer, text_snapshot = content, last_snapshot
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Reply with exactly one tool call. Valid tools: {', '.join(VALID_TOOLS)}. "
                            f"If you have the final answer, call done with it as the result. "
                            f"The browser is currently on: {page.url}",
                        }
                    )
                    continue

                name, args = call
                if name not in VALID_TOOLS:
                    print(f"[{step}] unknown tool {name!r}")
                    messages.append(
                        {"role": "user", "content": f"'{name}' is not a tool. Valid tools: {', '.join(VALID_TOOLS)}."}
                    )
                    continue
                print(f"[{step}] {name} {json.dumps(args)[:200]}")

                if name == "done":
                    result = args.get("result", "")
                    break

                outcome = await act(page, name, args)
                print(f"      -> {outcome[:160]}")

                # Cheap loop detection: same action 3 times in a row.
                recent.append(f"{name}:{json.dumps(args, sort_keys=True)}")
                nudge = ""
                if len(recent) >= 3 and len(set(recent[-3:])) == 1:
                    nudge = "\nYou have repeated this exact action 3 times. Try something different."

                shrink_old_observations(messages)
                snapshot = await observe(page)
                last_snapshot = snapshot
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": f"{outcome}{nudge}\n\n--- PAGE ---\n{snapshot}",
                    }
                )
            else:
                print(f"Hit the step limit ({max_steps}) without done().")
        finally:
            await browser.close()

    if result in (None, "", [], {}) and text_answer:
        print("Using the model's earlier plain-text answer.")
        result, last_snapshot = text_answer, text_snapshot
    return save_results(task, result, last_snapshot, max_results, is_default)


def extract_stories(text: str) -> list[dict] | None:
    """Find {"headline": ..., "link": ...} objects embedded in plain text, e.g. one per numbered line."""
    decoder = json.JSONDecoder()
    found, pos = [], text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            end = pos + 1
        else:
            if {"headline", "link"} <= set(obj):
                found.append(obj)
        pos = text.find("{", end)
    return found or None


MD_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")
BARE_URL = re.compile(r"https?://[^\s<>\"')\]}]+")
GENERIC_LABELS = {"link", "story link", "article link", "url", "source", "here", "article", "read more"}


def extract_link_lines(text: str) -> list[dict] | None:
    """Turn a text list with one link per line into stories.

    Returns None if any line doesn't fit (apart from an intro ending in ":" or a closing "Done"),
    so summaries and other prose are never dropped.
    """
    found = []
    for line in filter(None, (ln.strip() for ln in text.splitlines())):
        md, bare = MD_LINK.findall(line), BARE_URL.findall(line)
        if len(bare) == 1:
            if md:
                label, url = md[0]
                title = MD_LINK.sub("" if label.strip().lower() in GENERIC_LABELS else lambda m: m.group(1), line)
            else:
                url = bare[0].rstrip(".,;:!?")
                title = line.replace(url, "").replace("()", "")
            title = re.sub(r"^(\d+[.)]|[-*•])(\s+|$)", "", title.strip()).strip(" -–—:|")
            title = re.sub(r"^(headline|title):\s*", "", title, flags=re.IGNORECASE)
            found.append({"headline": title or url, "link": url})
        elif bare or not (line.endswith(":") and not found or line.lower().rstrip(".") == "done"):
            return None
    return found or None


def plain(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().casefold()


def lookup_stories(text: str, page_links: list[tuple[str, str]]) -> list[dict] | None:
    """For a numbered or bulleted list without URLs, find each headline's link on the page.

    Returns None unless every line is a list item (or intro/closing) and at least one matches.
    """
    found = []
    for line in filter(None, (ln.strip() for ln in text.splitlines())):
        m = re.match(r"(?:\d+[.)]|[-*•])\s+(.+)", line)
        if m:
            title = re.sub(r"^(headline|title):\s*", "", m.group(1).strip(' "*'), flags=re.IGNORECASE)
            key = plain(title)
            link = next((u for label, u in page_links if key and plain(label) == key), "")
            found.append({"headline": title, "link": link})
        elif not (line.endswith(":") and not found or line.lower().rstrip(".") == "done"):
            return None
    return found if any(i["link"] for i in found) else None


def normalize(result, snapshot: str = ""):
    """Turn the model's answer, whatever shape it came in, into structured data (None = just text)."""
    data = result
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            pass
    # A list of strings may hold one story per string, or every story in a single string.
    is_text_list = isinstance(data, list) and data and all(isinstance(i, str) for i in data)
    if isinstance(data, str) or is_text_list:
        text = "\n".join(data) if is_text_list else data
        # Join an item split over two lines: "[Link](url)" + "Headline: ...", or "Headline: ..." + "Link: url".
        text = re.sub(r"(\[[^\]\n]*\blink\]\(\S+\))\s*\n\s*(?:headline|title):", r"\1", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*\n\s*(?:link|url):\s*(?=\S*https?://)", " - ", text, flags=re.IGNORECASE)
        # URLs that hit the snapshot's length limit are incomplete, so leave them out.
        links = [(t, u) for t, u in re.findall(r'^\[\d+\] link "(.*)" -> (\S+)$', snapshot, re.M) if t and len(u) < MAX_HREF]
        stories = extract_stories(text) or extract_link_lines(text)
        for story in stories or []:
            if story["headline"] == story["link"]:  # link without a title: use the page's own
                story["headline"] = next((t for t, u in links if u == story["link"]), story["link"])
        return stories or lookup_stories(text, links) or (data if is_text_list else None)
    return data


def save_results(task: str, result, last_snapshot: str, max_results: int, is_default: bool) -> bool:
    """Parse, trim and check the answer, then write results.json and results.html."""
    parsed = normalize(result, last_snapshot)

    # Small models often overshoot, so enforce the limit here.
    if isinstance(parsed, list) and len(parsed) > max_results:
        print(f"Model returned {len(parsed)} items; keeping the first {max_results}.")
        parsed = parsed[:max_results]

    # Grounding check: every link should appear in the last page snapshot the model saw.
    # Only the default task requires links; custom tasks may return items without them.
    if isinstance(parsed, list) and any(isinstance(i, dict) for i in parsed):
        for item in parsed:
            link = item.get("link") if isinstance(item, dict) else None
            if not link and not is_default:
                continue
            if not link or str(link)[:MAX_HREF] not in last_snapshot:
                print(f"WARNING: not in last snapshot (possible hallucination): {item}")

    else:
        for url in BARE_URL.findall(str(result if parsed is None else parsed)):
            if url.rstrip(".,;:!?")[:MAX_HREF] not in last_snapshot:
                print(f"WARNING: not in last snapshot (possible hallucination): {url}")

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(f"{DATA_DIR}/results.json", "w", encoding="utf-8") as f:
        json.dump({"task": task, "raw_result": result, "parsed": parsed}, f, indent=2, ensure_ascii=False)
    with open(f"{DATA_DIR}/results.html", "w", encoding="utf-8") as f:
        f.write(render_html(task, result if parsed is None else parsed))

    if result in (None, ""):
        print("\nNo result.")
    else:
        print("\nResult:")
        print(result if parsed is None else json.dumps(parsed, indent=2, ensure_ascii=False))
    print("\nSaved to data/results.html and data/results.json")
    return result not in (None, "")


def linkify(text: str) -> str:
    """Escape plain text, making Markdown links and bare http(s) URLs clickable."""
    out, pos = [], 0
    for m in re.finditer(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)|https?://[^\s<>\"')\]}]+", text):
        url, tail = m.group(2), ""
        if url is None:
            url = m.group(0).rstrip(".,;:!?")
            tail = m.group(0)[len(url):]
        out.append(f'{escape(text[pos:m.start()])}<a href="{escape(url)}">{escape(m.group(1) or url)}</a>{escape(tail)}')
        pos = m.end()
    return "".join(out) + escape(text[pos:])


def render_value(value) -> str:
    """One value as HTML. Everything is escaped, and only http(s) URLs become links."""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    text = escape(str(value))
    if re.fullmatch(r"https?://\S+", str(value)):
        return f'<a href="{text}">{text}</a>'
    return linkify(str(value))


def render_html(task: str, data) -> str:
    """Turn the answer into a standalone page: story list, table, plain list or text."""
    if data in (None, "", [], {}):
        body = "<p>No result.</p>"
    elif isinstance(data, list) and all(isinstance(i, dict) and set(i) == {"headline", "link"} for i in data):
        rows = []
        for item in data:
            title, link = escape(str(item["headline"])), str(item["link"])
            if re.fullmatch(r"https?://\S+", link):
                title = f'<a href="{escape(link)}">{title}</a>'
            rows.append(f"<li>{title}<br><small>{escape(link)}</small></li>")
        body = f"<ol>{''.join(rows)}</ol>"
    elif isinstance(data, list) and all(isinstance(i, dict) for i in data):
        keys = list(dict.fromkeys(k for item in data for k in item))
        head = "".join(f"<th>{escape(str(k))}</th>" for k in keys)
        rows = "".join(
            "<tr>" + "".join(f"<td>{render_value(item.get(k, ''))}</td>" for k in keys) + "</tr>" for item in data
        )
        body = f"<table><tr>{head}</tr>{rows}</table>"
    elif isinstance(data, list):
        body = f"<ol>{''.join(f'<li>{render_value(i)}</li>' for i in data)}</ol>"
    elif isinstance(data, dict):
        rows = "".join(f"<tr><th>{escape(str(k))}</th><td>{render_value(v)}</td></tr>" for k, v in data.items())
        body = f"<table>{rows}</table>"
    else:
        body = f"<pre>{linkify(str(data))}</pre>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Browser agent results</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 48rem; margin: 2rem auto; padding: 0 1rem; overflow-wrap: anywhere; }}
li {{ margin-bottom: .75rem; white-space: pre-line; }}
small {{ opacity: .7; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #8886; padding: .5rem; text-align: left; vertical-align: top; }}
pre {{ font: inherit; white-space: pre-wrap; }}
</style>
</head>
<body>
<h1>Browser agent results</h1>
<p><strong>Task:</strong> {escape(task)}</p>
{body}
</body>
</html>
"""


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="browse", description="Run a browser task with a local LLM.")
    p.add_argument("task", nargs="?", help="what to do, in plain language (default: TASK, or top Hacker News stories)")
    p.add_argument("--max-results", type=positive_int, default=MAX_RESULTS, help="most items to keep (default: %(default)s)")
    p.add_argument("--max-steps", type=positive_int, default=MAX_STEPS, help="step limit (default: %(default)s)")
    # Handled by the ./browse wrapper on the host; listed here so it shows up in --help.
    p.add_argument("--open", action="store_true", help="open the HTML results when finished (./browse only)")
    return p.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    check_ollama()
    ok = asyncio.run(main(cli.task or os.getenv("TASK"), cli.max_results, cli.max_steps))
    sys.exit(0 if ok else 1)
