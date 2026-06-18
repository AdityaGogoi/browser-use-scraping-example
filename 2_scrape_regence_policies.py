"""
Regence Reimbursement Policy Scraper
=====================================
Architecture:
  Phase 1A — Python launches a Playwright browser and holds its reference.
              browser-use Agent is given a CDP endpoint to connect to — it
              can navigate/interact but CANNOT close the browser.

  Phase 1B — Agent has finished. Python reads page.content() from its own
              Playwright reference and saves raw HTML. No LLM involved.

  Phase 2  — BeautifulSoup parses HTML into clean policy row chunks. No LLM.

  Phase 3  — LLM (direct API) reads each chunk and returns JSON. No browser.
"""

import asyncio
import json
import os
import re
from datetime import datetime

from bs4 import BeautifulSoup
from browser_use import Agent
from browser_use.llm import ChatOpenAI
from browser_use.browser import BrowserProfile, BrowserSession
from dotenv import load_dotenv
from openai import OpenAI
from playwright.async_api import async_playwright

load_dotenv()

# ─── Config ──────────────────────────────────────────────────────────────────
TARGET_URL      = "https://www.regence.com/provider/library/policies-guidelines/reimbursement-policy"
ZIP_CODE        = "98006"
OUTPUT_DIR      = os.path.dirname(os.path.abspath(__file__))
WEBPAGES_DIR    = os.path.join(OUTPUT_DIR, "webpages")
POLICY_INFO_DIR = os.path.join(OUTPUT_DIR, "policy_info")
POLICY_PDFS_DIR = os.path.join(OUTPUT_DIR, "policy_pdfs")
HTML_DUMP_FILE  = os.path.join(WEBPAGES_DIR, "raw_page.html")
NAV_MODEL       = "google/gemini-2.5-flash-lite"
PARSE_MODEL     = "google/gemini-2.5-flash-lite"
ROWS_PER_CHUNK  = 30

# ── Create output folders if they don't exist ─────────────────────────────────
for _dir in (WEBPAGES_DIR, POLICY_INFO_DIR, POLICY_PDFS_DIR):
    os.makedirs(_dir, exist_ok=True)
# ─────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1A — Python launches browser; agent navigates via CDP
# ══════════════════════════════════════════════════════════════════════════════

async def navigate_and_dump_html() -> str:
    """
    Uses a threading approach to share state between Playwright and browser-use:
    1. Python launches Playwright Chromium with a fixed remote-debugging port.
    2. browser-use Agent connects to the same Chrome via that CDP port.
    3. After agent.run() finishes, Python uses its own Playwright page
       (which was never closed) to call page.content().
    4. HTML saved to disk; everything closed cleanly.
    """
    import socket

    def find_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            return s.getsockname()[1]

    port = find_free_port()
    cdp_url = f"http://localhost:{port}"

    async with async_playwright() as pw:
        # ── Python launches Chrome with remote debugging exposed ──────────────
        browser = await pw.chromium.launch(
            headless=False,
            args=[f"--remote-debugging-port={port}"],
        )
        context = await browser.new_context()
        page    = await context.new_page()
        await page.goto(TARGET_URL, wait_until="domcontentloaded")
        await asyncio.sleep(2)  # let page settle before agent connects

        # ── browser-use connects to the same Chrome via CDP ───────────────────
        llm = ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            model=NAV_MODEL,
        )

        profile = BrowserProfile(
            headless=False,
            cdp_url=cdp_url,
        )
        session = BrowserSession(browser_profile=profile)

        task = f"""
        The browser is already open at: {TARGET_URL}
        Do NOT navigate away from this page.

        ── STEP 1: Dismiss the ZIP code popup ──────────────────────────────────
        A modal popup titled "ZIP code" appears on the page.
        Execute each of the following as SEPARATE actions — do not chain them:

          ACTION 1: evaluate this JavaScript (keep it short so it does not terminate early):
                document.querySelector('input[id="zip-code-field"]') && (function(){{
                    var el = document.querySelector('input[id="zip-code-field"]');
                    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype,'value').set.call(el,'{ZIP_CODE}');
                    el.dispatchEvent(new Event('input',{{bubbles:true}}));
                    el.dispatchEvent(new Event('change',{{bubbles:true}}));
                    return 'done';
                }})();

          ACTION 2: wait 1 second (separate wait action, not chained to ACTION 1)

          ACTION 3: click the "Set ZIP" button using the click action (index-based, not via JS)

          ACTION 4: wait 2 seconds (separate wait action)

        IMPORTANT RULES:
          - Each of the 4 actions above must be issued as its own separate step.
          - Do NOT chain evaluate + click in one multi-action step.
          - If the "Set ZIP" button cannot be found after ACTION 1, skip ACTION 3 — popup already closed.
          - After ACTION 4, move on to Step 2 regardless of whether the popup closed.

        ── STEP 2: Scroll to load all content ──────────────────────────────────
        IMPORTANT: Execute this step even if Step 1 seemed to fail.
        Do NOT click any links, policy names, or section headers.

          a) Scroll down 2 pages at a time, pausing 2 seconds between scrolls.
          b) After each scroll, note how many pages remain below.
          c) When you see "0.0 pages below" — STOP. You are at the bottom.
          d) Do NOT scroll past the bottom or try to scroll after reaching it.

        ── STEP 3: Call done() ─────────────────────────────────────────────────
        After reaching the bottom of the page, call done() immediately.
        Do NOT extract any data — Python handles that after you finish.
        """

        agent = Agent(task=task, llm=llm, browser_session=session)
        await agent.run()

        # ── Phase 1B: Python reads HTML from its own page (still alive) ──────
        print("\n" + "=" * 60)
        print("💾 PHASE 1B — Python dumps rendered HTML...")
        print("=" * 60)

        # Reload page state in case browser-use navigated within same origin
        html = await page.content()

        # Extract session cookies BEFORE closing — used by Phase 4 to bypass ZIP popup
        cookies = await context.cookies()
        await browser.close()

    with open(HTML_DUMP_FILE, "w", encoding="utf-8") as f:
        f.write(html)

    size_kb = len(html) / 1024
    print(f"   ✅ HTML dumped ({size_kb:.1f} KB): {HTML_DUMP_FILE}")
    print(f"   🍪 Captured {len(cookies)} session cookies for PDF phase")
    return HTML_DUMP_FILE, cookies


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — Python: parse HTML → clean policy row chunks (no LLM)
# ══════════════════════════════════════════════════════════════════════════════

def parse_html_to_chunks(html_path: str) -> list[list[str]]:
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    rows = []

    # Strategy 1: <tr> rows containing a reimbursement-policy link
    for tr in soup.find_all("tr"):
        a_tag = tr.find("a", href=True)
        if not a_tag:
            continue
        href = a_tag.get("href", "")
        if "reimbursement-policy" not in href:
            continue
        cells = tr.find_all("td")
        if len(cells) < 2:
            continue
        policy_name = a_tag.get_text(strip=True)
        url = href if href.startswith("http") else f"https://www.regence.com{href}"
        rest = [c.get_text(strip=True) for c in cells if c.get_text(strip=True) != policy_name]
        rows.append(f"Policy: {policy_name} | URL: {url} | " + " | ".join(rest))

    # Strategy 2 fallback: scan all <a> tags with reimbursement-policy in href
    if len(rows) < 10:
        print("   ⚠️  Table strategy found few rows — falling back to link scan")
        for a_tag in soup.find_all("a", href=re.compile(r"reimbursement-policy")):
            href = a_tag.get("href", "")
            url = href if href.startswith("http") else f"https://www.regence.com{href}"
            name = a_tag.get_text(strip=True)
            parent_text = a_tag.parent.get_text(separator=" | ", strip=True) if a_tag.parent else ""
            rows.append(f"Policy: {name} | URL: {url} | {parent_text}")

    print(f"   📋 Found {len(rows)} policy rows in HTML")
    chunks = [rows[i:i + ROWS_PER_CHUNK] for i in range(0, len(rows), ROWS_PER_CHUNK)]
    print(f"   📦 Split into {len(chunks)} chunk(s) of up to {ROWS_PER_CHUNK} rows each")
    return chunks


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — LLM: extract structured JSON from each chunk (no browser)
# ══════════════════════════════════════════════════════════════════════════════

PARSE_SYSTEM_PROMPT = """
You are a precise data extraction assistant.
Extract every policy entry from the rows given and return ONLY a valid JSON array.
No markdown fences, no explanation, no preamble.

Each object must have exactly:
  - policy_name:    full policy name (string)
  - url:            absolute URL; prepend "https://www.regence.com" if relative (string)
  - applies_to:     line of business e.g. "Commercial", "Medicare Advantage" (string)
  - effective_date: YYYY-MM-DD, assume 1st of month if only month/year, or null
  - policy_number:  as a string, or null

Output: [ { ... }, { ... } ]
""".strip()


def parse_chunk(client: OpenAI, chunk: list[str], idx: int, total: int) -> list[dict]:
    chunk_text = "\n".join(chunk)
    print(f"   🔍 Chunk {idx+1}/{total} ({len(chunk)} rows, {len(chunk_text):,} chars)...")
    response = client.chat.completions.create(
        model=PARSE_MODEL,
        max_tokens=8000,
        messages=[
            {"role": "system", "content": PARSE_SYSTEM_PROMPT},
            {"role": "user",   "content": f"Extract all policies:\n\n{chunk_text}"},
        ],
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r'^```(?:json)?\s*', '', raw)
    raw = re.sub(r'\s*```$', '', raw).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and "policies" in parsed:
            return parsed["policies"]
    except json.JSONDecodeError as e:
        print(f"   ⚠️  JSON error chunk {idx+1}: {e}")
        last = raw.rfind('},')
        if last > 0:
            try:
                return json.loads(raw[:last+1] + ']')
            except Exception:
                pass
    return []


def deduplicate(policies: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for p in policies:
        key = p.get("url", "").strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def parse_all_chunks(chunks: list[list[str]]) -> list[dict]:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
    all_policies = []
    for i, chunk in enumerate(chunks):
        policies = parse_chunk(client, chunk, i, len(chunks))
        print(f"      → {len(policies)} policies from chunk {i+1}")
        all_policies.extend(policies)
    deduped = deduplicate(all_policies)
    print(f"\n   ✅ {len(deduped)} unique policies (from {len(all_policies)} raw)")
    return deduped


def save_results(policies: list[dict]) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(POLICY_INFO_DIR, f"regence_policies_{timestamp}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"policies": policies}, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Saved: {out}  ({len(policies)} policies)")
    return out



# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — Download each policy page as PDF using Playwright
# ══════════════════════════════════════════════════════════════════════════════

def make_pdf_filename(policy: dict) -> str:
    """Build a unique, filesystem-safe PDF filename from policy fields."""
    def sanitize(s: str) -> str:
        s = s.strip()
        s = re.sub(r'[\\/:*?"<>|]', '', s)   # remove illegal chars
        s = re.sub(r'\s+', '_', s)            # spaces to underscores
        return s[:80]                          # cap length per segment

    name   = sanitize(policy.get("policy_name", "unknown"))
    app_to = sanitize(policy.get("applies_to",  "unknown"))
    num    = sanitize(str(policy.get("policy_number", "unknown")))
    date   = sanitize(str(policy.get("effective_date", "unknown")))
    return f"{name}__{app_to}__{num}__{date}.pdf"


async def download_policies_as_pdfs(policies: list[dict], cookies: list[dict]) -> list[dict]:
    """
    For each policy, open the URL in a headless Playwright browser and
    print to PDF. Saves into POLICY_PDFS_DIR.
    Session cookies from Phase 1 are injected so the ZIP popup does not reappear.
    Returns a new list of dicts with the added "PDF Name" field.
    """
    downloads = []
    total = len(policies)

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context()

        # Inject Phase 1 session cookies so the ZIP popup is already dismissed
        if cookies:
            await context.add_cookies(cookies)
            print(f"   🍪 Injected {len(cookies)} session cookies into PDF browser")

        for idx, policy in enumerate(policies, 1):
            url      = policy.get("url", "")
            pdf_name = make_pdf_filename(policy)
            pdf_path = os.path.join(POLICY_PDFS_DIR, pdf_name)

            print(f"   [{idx}/{total}] {policy['policy_name']} → {pdf_name}")

            try:
                page = await context.new_page()
                await page.goto(url, wait_until="networkidle", timeout=30000)
                await page.wait_for_timeout(1500)   # let JS render settle

                # Option D: surgically hide only elements with position:fixed
                # or position:sticky via computed style — no selector guessing,
                # content layout is completely untouched.
                await page.evaluate("""
                    [...document.querySelectorAll('*')]
                        .filter(el => {
                            const pos = getComputedStyle(el).position;
                            return pos === 'fixed' || pos === 'sticky';
                        })
                        .forEach(el => el.style.setProperty('display', 'none', 'important'));
                """)

                await page.pdf(
                    path=pdf_path,
                    format="A4",
                    print_background=True,           # preserve colours/backgrounds
                    margin={"top": "1cm", "bottom": "1cm",
                            "left": "1cm",  "right": "1cm"},
                )
                await page.close()
                record = {**policy, "PDF Name": pdf_name}
                print(f"      ✅ Saved")
            except Exception as e:
                print(f"      ❌ Failed: {e}")
                record = {**policy, "PDF Name": None}

            downloads.append(record)

        await browser.close()

    return downloads


def save_downloads(downloads: list[dict]) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(POLICY_INFO_DIR, f"regence_downloads_{timestamp}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"policies": downloads}, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Downloads manifest saved: {out}  ({len(downloads)} entries)")
    return out

# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

async def main():
    print("=" * 60)
    print("🚀 PHASE 1 — Python launches browser; agent navigates...")
    print("=" * 60)
    html_path, session_cookies = await navigate_and_dump_html()

    print("\n" + "=" * 60)
    print("🔎 PHASE 2 — Python parses HTML into row chunks...")
    print("=" * 60)
    chunks = parse_html_to_chunks(html_path)

    if not chunks:
        print("❌ No rows found. Open raw_page.html to inspect the page structure.")
        return

    print("\n" + "=" * 60)
    print("🧠 PHASE 3 — LLM extracts JSON from each chunk...")
    print("=" * 60)
    policies = parse_all_chunks(chunks)

    if policies:
        print("\n📋 Sample (first 3):")
        for p in policies[:3]:
            print(json.dumps(p, indent=4))
    else:
        print("\n⚠️  No policies extracted. Inspect raw_page.html.")

    save_results(policies)

    print("\n" + "=" * 60)
    print("📄 PHASE 4 — Downloading policy pages as PDFs...")
    print("=" * 60)
    downloads = await download_policies_as_pdfs(policies, session_cookies)
    save_downloads(downloads)


if __name__ == "__main__":
    asyncio.run(main())