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
    "Go to https://news.ycombinator.com and find the top {n} stories in order."
)
# Added to tasks that ask for a list of stories: the model only finds the page, then pick_group() takes over.
LIST_HINT = "Open the page that lists them, then call done with the result \"ready\". Do not write the list yourself."
# Added to other tasks so the answer can be parsed and rendered.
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


# Groups the page's visible links by the markup around them. A site's headlines nearly always share
# the same markup, so they end up in one group, in page order.
GROUPS_JS = """
() => {
  const name = e => e.tagName.toLowerCase() + [...e.classList].filter(c => !/\\d/.test(c)).sort().map(c => '.' + c).join('');
  const groups = new Map();
  for (const el of document.querySelectorAll('a[href]')) {
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width === 0 || r.height === 0 || st.visibility === 'hidden' || st.display === 'none') continue;
    if (!/^https?:/.test(el.href)) continue;
    const inner = el.querySelector('h1, h2, h3, h4');
    const label = (inner || el).innerText.trim().replace(/\\s+/g, ' ').slice(0, 300);
    if (!/\\p{L}/u.test(label)) continue;  // icons and bare numbers
    // Skip links in the middle of running text.
    const para = el.closest('p');
    if (para && para.innerText.trim().length > label.length * 1.5) continue;
    // Key: up to the nearest heading if there is one (layouts vary around it), else three ancestors.
    const heading = el.closest('h1, h2, h3, h4');
    let key = name(el), up = el;
    if (inner) key = 'a>' + inner.tagName;
    else if (heading) while (up !== heading) { up = up.parentElement; key = (up === heading ? up.tagName : name(up)) + '>' + key; }
    else for (let i = 0; i < 3 && up.parentElement; i++) { up = up.parentElement; key = name(up) + '>' + key; }
    const area = el.closest('nav, aside, footer');
    if (area) key = area.tagName + ' ' + key;
    if (!groups.has(key)) groups.set(key, new Map());
    const g = groups.get(key);
    if (!g.has(el.href)) g.set(el.href, {headline: label, link: el.href});
  }
  return [...groups.values()].map(g => [...g.values()]);
}
"""

PICK_PROMPT = (
    "Links from a web page have been sorted into groups. You get a task and some examples from each group. "
    "Reply with the letter of the group that holds the headlines the task asks for. "
    "Headlines are titles of individual stories, not menus, section names, tags, comment counts, "
    "authors, dates, source sites or ads."
)

NUMBER_WORDS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))
ITEM = r"(?:stories|articles|headlines|news|posts|papers)\b"


def list_size(task: str) -> int | None:
    """How many stories a task asks for: a number, 0 if it wants a list but gives none, None if it isn't a list task."""
    text = re.sub(r"https?://\S+", " ", task.lower())
    # These need more than headlines and links, so the model has to write the answer itself.
    if re.search(r"\b(summar\w*|explain|why|how many|compare|points?|scores?|upvotes|authors?|prices?|dates?)\b", text):
        return None
    m = re.search(rf"\b(\d+|{'|'.join(NUMBER_WORDS)})\s+(?:[\w'-]+\s+){{0,4}}?{ITEM}", text)
    if m:
        return NUMBER_WORDS.get(m.group(1)) or int(m.group(1))
    return 0 if re.search(rf"\b(top|latest|newest|recent|first|list|all)\s+(?:[\w'-]+\s+){{0,4}}?{ITEM}", text) else None


def is_target_page(task: str, url: str) -> bool:
    """True if the task names one page, that page is open, and the task doesn't ask for more navigation."""
    def key(u: str) -> str:
        return re.sub(r"^https?://(www\.)?", "", u.rstrip(".,;:!?)\"'")).rstrip("/").lower()

    urls = re.findall(r"https?://\S+", task)
    more = re.search(r"\b(click|search|log ?in|sign in|scroll|next page|section|tab)\b", task, re.IGNORECASE)
    return len(urls) == 1 and not more and key(urls[0]) == key(url)


def rank_groups(groups: list[list[dict]]) -> list[list[dict]]:
    """Drop groups that can't be headlines (too few links, or very short text) and put the likeliest first."""
    def score(g: list[dict]) -> float:
        lengths = sorted(len(i["headline"]) for i in g)
        return min(len(g), 30) * min(lengths[len(g) // 2], 80)

    def typical(g: list[dict]) -> int:
        return sorted(len(i["headline"]) for i in g)[len(g) // 2]

    return sorted((g for g in groups if len(g) >= 3 and typical(g) >= 15), key=score, reverse=True)[:8]


async def pick_group(client: httpx.AsyncClient, task: str, groups: list[list[dict]]) -> list[dict]:
    """Have the model say which group holds the stories. Headlines and links always come from the page."""
    groups = rank_groups(groups)
    if len(groups) < 2:
        return groups[0] if groups else []
    letters = "ABCDEFGH"[: len(groups)]
    listing = "\n\n".join(
        f"Group {letter} ({len(g)} links):\n" + "\n".join(f'- {i["headline"][:120]}' for i in g[:4])
        for letter, g in zip(letters, groups)
    )
    r = await client.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": PICK_PROMPT},
                {"role": "user", "content": f"{listing}\n\nTask: {task}\nWhich group holds the headlines?"},
            ],
            "stream": False,
            # Ollama constrains the reply to this schema, so the model can only name a real group.
            "format": {
                "type": "object",
                "properties": {"group": {"type": "string", "enum": list(letters)}},
                "required": ["group"],
            },
            "options": {"temperature": 0, "num_ctx": NUM_CTX},
        },
        timeout=300,
    )
    r.raise_for_status()
    try:
        choice = letters.index(json.loads(r.json()["message"]["content"])["group"])
    except (ValueError, KeyError, TypeError):  # ValueError covers bad JSON too
        choice = 0
    print(f"      group {letters[choice]} of {letters[0]}-{letters[-1]}: {groups[choice][0]['headline'][:80]!r}, ...")
    return groups[choice]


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


async def main(custom_task: str | None, max_results: int | None, max_steps: int) -> bool:
    """Run the agent loop. Returns True if the model produced an answer."""
    task = custom_task or DEFAULT_TASK.format(n=max_results or MAX_RESULTS)
    wanted = list_size(task)
    is_list = wanted is not None
    # An explicit --max-results is a cap; otherwise use the number in the task.
    count = min(wanted or max_results or MAX_RESULTS, max_results or wanted or MAX_RESULTS)
    prompt = f"{task}\n{LIST_HINT if is_list else FORMAT_HINT}"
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
    ready = False

    async with async_playwright() as pw, httpx.AsyncClient() as client:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            for step in range(1, max_steps + 1):
                if is_list and last_snapshot and is_target_page(task, page.url):
                    ready = True
                    break
                msg = await decide(client, messages)
                messages.append(msg)
                call = extract_tool_call(msg)
                if call is None and text_answer and (msg.get("content") or "").strip().lower() == "done":
                    call = ("done", {})
                if is_list and last_snapshot and (call is None or call[0] == "done"):
                    ready = True
                    break
                if call is None:
                    print(f"[{step}] no usable tool call: {msg.get('content', '')[:200]!r}")
                    content = (msg.get("content") or "").strip()
                    # Skip announcements such as "I will now find the stories."
                    plan = re.match(r"(now,? )?(i'll|i will|i am going to|i'm going to|i need to|let me|let's)\b", content.lower())
                    if last_snapshot and content and not plan and text_answer is None:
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
                if not outcome.startswith("ERROR"):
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
                ready = is_list and bool(last_snapshot)

            if ready:
                groups = await page.evaluate(GROUPS_JS)
                print(f"Finding {count} stories on {page.url}")
                result = (await pick_group(client, task, groups))[:count]
        finally:
            await browser.close()

    if is_list:
        note = "" if len(result or []) == count else f"Found {len(result or [])} of the {count} stories requested."
        return save_results(task, result or None, None, count, note)
    if result in (None, "", [], {}) and text_answer:
        print("Using the model's earlier plain-text answer.")
        result, last_snapshot = text_answer, text_snapshot
    return save_results(task, result, last_snapshot, max_results or MAX_RESULTS)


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
            else:
                end = pos + 1  # look for stories nested inside, e.g. {"stories": [...]}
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


def stories_from_page(text: str, page_links: list[tuple[str, str]]) -> list[dict] | None:
    """Last resort for any other format, including broken JSON: ignore the layout, find the page's
    URLs in the answer, and take each headline from the page.

    Returns None if the answer has much text besides headlines and URLs, so prose is never dropped.
    """
    urls = list(dict.fromkeys(u.rstrip(".,;:!?") for u in BARE_URL.findall(text)))
    # Several links can share a URL (e.g. an image and a headline); the longest label is the headline.
    titles = {u: max((t for t, link in page_links if link == u), key=len, default="") for u in urls}
    if len(urls) < 2 or sum(bool(t) for t in titles.values()) * 2 < len(urls):
        return None
    known = set(plain(" ".join(titles.values())).split())
    extra = [w for w in plain(BARE_URL.sub(" ", text)).split() if w not in known]
    if len(extra) > 15 + 4 * len(urls):
        return None
    return [{"headline": titles[u] or u, "link": u} for u in urls]


def normalize(result, snapshot: str = ""):
    """Turn the model's answer, whatever shape it came in, into structured data (None = just text)."""
    data = result
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            pass
    if not data or (isinstance(data, list) and all(isinstance(i, dict) for i in data)):
        return data or None

    # A list of strings may hold one story per string, or every story in a single string.
    if isinstance(data, list) and all(isinstance(i, str) for i in data):
        text = "\n".join(data)
    else:
        text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    # Join an item split over two lines: "[Link](url)" + "Headline: ...", or "Headline: ..." + "Link: url".
    text = re.sub(r"(\[[^\]\n]*\blink\]\(\S+\))\s*\n\s*(?:headline|title):", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\n\s*(?:link|url):\s*(?=\S*https?://)", " - ", text, flags=re.IGNORECASE)
    # URLs that hit the snapshot's length limit are incomplete, so leave them out.
    links = [(t, u) for t, u in re.findall(r'^\[\d+\] link "(.*)" -> (\S+)$', snapshot, re.M) if t and len(u) < MAX_HREF]

    stories = extract_stories(text)
    if not stories and not isinstance(data, dict):
        stories = extract_link_lines(text)
    for story in stories or []:
        if story["headline"] == story["link"]:  # link without a title: use the page's own
            story["headline"] = next((t for t, u in links if u == story["link"]), story["link"])
    return (
        stories
        or stories_from_page(text, links)
        or lookup_stories(text, links)
        or (None if isinstance(data, str) else data)
    )


def save_results(task: str, result, last_snapshot: str | None, max_results: int, note: str = "") -> bool:
    """Parse, trim and check the answer, then write results.json and results.html.

    last_snapshot is None when the links came straight from the page and need no checking.
    """
    parsed = normalize(result, last_snapshot or "")

    # Small models often overshoot, so enforce the limit here.
    if isinstance(parsed, list) and len(parsed) > max_results:
        print(f"Model returned {len(parsed)} items; keeping the first {max_results}.")
        parsed = parsed[:max_results]

    # Grounding check: every link the model wrote should appear in the last page snapshot it saw.
    if last_snapshot is not None:
        for url in BARE_URL.findall(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)):
            if url.rstrip(".,;:!?")[:MAX_HREF] not in last_snapshot:
                print(f"WARNING: not in last snapshot (possible hallucination): {url}")

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(f"{DATA_DIR}/results.json", "w", encoding="utf-8") as f:
        json.dump({"task": task, "raw_result": result, "parsed": parsed}, f, indent=2, ensure_ascii=False)
    with open(f"{DATA_DIR}/results.html", "w", encoding="utf-8") as f:
        f.write(render_html(task, result if parsed is None else parsed, note))

    if result in (None, ""):
        print("\nNo result.")
    else:
        print("\nResult:")
        print(result if parsed is None else json.dumps(parsed, indent=2, ensure_ascii=False))
    if note:
        print(f"\nWARNING: {note}")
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


def render_html(task: str, data, note: str = "") -> str:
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
{f"<p><strong>Note:</strong> {escape(note)}</p>" if note else ""}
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
    p.add_argument("--max-results", type=positive_int, help=f"most items to keep (default: the number in the task, or {MAX_RESULTS})")
    p.add_argument("--max-steps", type=positive_int, default=MAX_STEPS, help="step limit (default: %(default)s)")
    # Handled by the ./browse wrapper on the host; listed here so it shows up in --help.
    p.add_argument("--open", action="store_true", help="open the HTML results when finished (./browse only)")
    return p.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    check_ollama()
    ok = asyncio.run(main(cli.task or os.getenv("TASK"), cli.max_results, cli.max_steps))
    sys.exit(0 if ok else 1)
