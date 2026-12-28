"""Minimal browser agent: observe -> decide -> act, in a loop.

Observe: turn the live page into a short text snapshot (numbered interactive elements).
Decide:  send task + history + snapshot to the LLM (Ollama native tool calling).
Act:     execute the one tool call it returned with Playwright.
"""
import asyncio
import json
import os
import re

import httpx
from playwright.async_api import Page, async_playwright

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434").rstrip("/")
MODEL = os.getenv("OLLAMA_MODEL", "hermes3:8b")
NUM_CTX = int(os.getenv("NUM_CTX", "16384"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "15"))
MAX_RESULTS = int(os.getenv("MAX_RESULTS", "10"))

TASK = os.getenv(
    "TASK",
    f"Go to https://news.ycombinator.com and find the top {MAX_RESULTS} stories in order. "
    f"Then call done with a JSON array of {MAX_RESULTS} objects, each with the keys "
    '"headline" and "link". Use each story\'s own title link, not its comments link.',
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
      .trim().replace(/\\s+/g, ' ').slice(0, 80);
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
            lines.append(f'[{el["id"]}] link "{el["label"]}" -> {el["href"][:120]}')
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


async def main() -> None:
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {TASK}\n\nThe browser is currently on a blank page, so start with goto."},
    ]
    recent: list[str] = []
    result = None
    last_snapshot = ""

    async with async_playwright() as pw, httpx.AsyncClient() as client:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            for step in range(1, MAX_STEPS + 1):
                msg = await decide(client, messages)
                messages.append(msg)
                call = extract_tool_call(msg)
                if call is None:
                    print(f"[{step}] no usable tool call: {msg.get('content', '')[:200]!r}")
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Reply with exactly one tool call. Valid tools: {', '.join(VALID_TOOLS)}. "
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
                print(f"Hit MAX_STEPS={MAX_STEPS} without done().")
        finally:
            await browser.close()

    os.makedirs("/data", exist_ok=True)
    # The model may hand back a JSON string or an already-structured list/dict.
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except json.JSONDecodeError:
            parsed = None
    else:
        parsed = result

    # The prompt asks for MAX_RESULTS items, but small models often overshoot, so enforce it here.
    if isinstance(parsed, list) and len(parsed) > MAX_RESULTS:
        print(f"Model returned {len(parsed)} items; keeping the first {MAX_RESULTS}.")
        parsed = parsed[:MAX_RESULTS]

    # Grounding check: every link should appear in the last page snapshot the model saw.
    if isinstance(parsed, list):
        for item in parsed:
            link = item.get("link") if isinstance(item, dict) else None
            if not link or link[:120] not in last_snapshot:
                print(f"WARNING: not in last snapshot (possible hallucination): {item}")

    with open("/data/results.json", "w", encoding="utf-8") as f:
        json.dump({"task": TASK, "parsed": parsed}, f, indent=2, ensure_ascii=False)
    # print(f"Final result: {result}")
    print("Saved to /data/results.json")


if __name__ == "__main__":
    asyncio.run(main())
