#!/usr/bin/env python3
"""
Shopify Inbox reply drafter.

For every shopper question it finds the product page row with the SAME product_id,
builds a list of facts from that row only, and writes a draft reply for the merchant
to review. Anything the product page cannot answer becomes a visible
[MERCHANT REQUIRED: ...] placeholder.

Design (so drafts stay based on real data):
  1. Facts are built by plain code from the matching product row. No model involved.
  2. If an OpenRouter key is present, the model is only asked to phrase those facts
     as a friendly message. Its output is then validated (product name present, full
     ingredient list/quoted text copied exactly, placeholders unchanged, no new
     numbers, no "safe"/"hypoallergenic" style claims). If validation fails, or there
     is no key / no network, the plain template draft is used instead.

Standard library only. Run:  python reply_drafter.py   (see README.md)
"""
import argparse
import csv
import html
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PRODUCTS = HERE / "Shopify Dev Store Product Pages"
DEFAULT_QUESTIONS = HERE / "Shopify Inbox Shopper Questions"
OUTPUT_DIR = HERE / "output"
ALIASES_FILE = HERE / "ingredient_aliases.json"
CURRENCY = "$"  # the price column has no currency symbol; change if needed
DEFAULT_MODEL = "openai/gpt-4o-mini"  # override with OPENROUTER_MODEL in .env

PLACEHOLDER_RE = re.compile(r"\[MERCHANT REQUIRED[^\]]*\]")


def need(what):
    return f"[MERCHANT REQUIRED: {what}]"


# --------------------------------------------------------------------------- loading

def load_env(path):
    """Minimal .env reader. Does not override variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def read_rows(source):
    """Read every CSV in a folder (or one CSV file). Detects tab vs comma separated."""
    source = Path(source)
    if source.is_dir():
        files = sorted(source.glob("*.csv"))
    elif source.is_file():
        files = [source]
    elif Path(str(source) + ".csv").is_file():
        files = [Path(str(source) + ".csv")]
    else:
        sys.exit(f"Not found: {source}")
    if not files:
        sys.exit(f"No .csv files in: {source}")
    rows = []
    for fp in files:
        with open(fp, newline="", encoding="utf-8-sig") as fh:
            header = fh.readline()
            fh.seek(0)
            delim = "\t" if header.count("\t") > header.count(",") else ","
            for r in csv.DictReader(fh, delimiter=delim):
                rows.append({(k or "").strip(): (v or "").strip() for k, v in r.items()})
    return rows


def load_products(source):
    products = {}
    for r in read_rows(source):
        pid = r.get("product_id", "").upper()
        if not pid:
            continue
        if pid in products:
            print(f"warning: duplicate product_id {pid}; using the last row", file=sys.stderr)
        products[pid] = r
    return products


def load_aliases():
    if ALIASES_FILE.exists():
        return json.loads(ALIASES_FILE.read_text(encoding="utf-8"))
    return {}


# --------------------------------------------------------------------------- understanding the question

TOPIC_RX = {
    "allergy": re.compile(r"\b(allerg\w*|anaphyla\w*|intoleran\w*)\b", re.I),
    "ingredients": re.compile(
        r"\b(ingredient\w*|contains?|containing|contained|made (?:with|of|from)|free (?:of|from)|vegan)\b", re.I),
    "usage": re.compile(
        r"\b(how (?:often|do i|to|should i|long)|direction\w*|instruction\w*|apply|application|"
        r"frequen\w*|times a (?:day|week)|daily|twice|once a)\b", re.I),
    "size_price": re.compile(
        r"(\b(?:prices?|costs?|how much|sizes?|bigger|smaller|trial|dollars?|cheap\w*|ml|oz|ounces?|grams?|"
        r"litres?|liters?)\b|\$|\b\d+\s?(?:ml|g|oz|l|kg)\b)", re.I),
    "age": re.compile(
        r"\b(ages?|aged|years? old|months? old|babies|baby|infants?|toddlers?|children|child|kids?|teens?)\b", re.I),
    "uses": re.compile(
        r"\b(what is (?:it|this) for|good for|used for|uses|help(?:s)? with|can i use)\b", re.I),
}
CATEGORY_MAP = {
    "allergen": ["allergy", "ingredients"], "allergy": ["allergy", "ingredients"],
    "ingredient": ["ingredients"], "ingredients": ["ingredients"],
    "usage": ["usage"], "directions": ["usage"],
    "size_price": ["size_price"], "size": ["size_price"], "price": ["size_price"],
    "age": ["age"], "uses": ["uses"],
}
AGE_RX = re.compile(
    r"\b(ages?|aged|years? old|months? old|babies|baby|infants?|toddlers?|children|child|kids?|adults?|teens?)\b", re.I)
SIZE_RX = re.compile(r"(\d+(?:\.\d+)?)\s?(ml|g|oz|l|kg)\b", re.I)
CROSS_RX = re.compile(
    r"cross|facilit|made (?:in|on)|manufactur|may contain|traces?|shared|produced|processed|handles?", re.I)
GENERIC_WORDS = {"oil", "butter", "extract", "seed", "flower", "root", "essential"}
ALLERGY_STOP = {"a", "an", "my", "severe", "serious", "bad", "food", "skin", "the", "mild", "real",
                "true", "no", "any", "an", "have", "has", "is", "of", "to", "contact"}


def detect_topics(q):
    text = q.get("question_text", "")
    topics = set(CATEGORY_MAP.get(q.get("question_category", "").strip().lower(), []))
    for topic, rx in TOPIC_RX.items():
        if rx.search(text):
            topics.add(topic)
    if "allergy" in topics or q.get("ingredient_mentioned", "").strip():
        topics.add("ingredients")
    return topics


def norm_term(term, aliases):
    words = [w for w in re.findall(r"[a-z]+", term.lower()) if w not in GENERIC_WORDS]
    key = " ".join(words) or term.lower().strip()
    if key not in aliases and key.endswith("s") and key[:-1] in aliases:
        key = key[:-1]
    return key


def extract_terms(q, product_name, aliases, topics):
    """Ingredient/allergen words the shopper asked about -> [(display, key)]."""
    terms, seen = [], set()

    def add(display, key):
        if key and key not in seen:
            seen.add(key)
            terms.append((display, key))

    for raw in re.split(r"[;,/]|\band\b", q.get("ingredient_mentioned", "")):
        raw = raw.strip()
        if raw:
            add(raw, norm_term(raw, aliases))

    if topics & {"ingredients", "allergy"}:
        text = q.get("question_text", "").lower()
        text = re.sub(re.escape(product_name.lower()), " ", text)
        for key in aliases:
            if re.search(rf"\b{re.escape(key)}s?\b", text):
                add(key, key)
        for m in re.finditer(r"\ballerg(?:y|ic|ies)\s+(?:to|of)\s+([a-z\- ]{2,30}?)"
                             r"(?=[.,!?;]|\s+(?:and|so|but|because|since|i|please|thanks)\b|$)", text):
            raw = m.group(1).strip()
            add(raw, norm_term(raw, aliases))
        for m in re.finditer(r"\b([a-z]+)\s+allerg(?:y|ies)\b", text):
            w = m.group(1)
            if w not in ALLERGY_STOP:
                add(w, norm_term(w, aliases))

    # a broad family term ("nut") is redundant once a specific member ("almond") is covered
    families = {k for k in aliases if aliases[k].get("family")}
    if any(k not in families for _, k in terms):
        terms = [(d, k) for d, k in terms if k not in families]
    return terms


# --------------------------------------------------------------------------- facts from the product row

class Facts:
    def __init__(self):
        self.lines, self.literals, self.review = [], [], []

    def add(self, line, literal=None):
        self.lines.append(line)
        if literal:
            self.literals.append(literal)


def split_ingredients(s):
    parts, cur, depth = [], [], 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch in ",;" and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def money(price):
    price = price.strip()
    return price if not price or not price[0].isdigit() else f"{CURRENCY}{price}"


def norm_size(s):
    m = SIZE_RX.search(s)
    if not m:
        return s.lower().replace(" ", "")
    num = float(m.group(1))
    return f"{num:g}{m.group(2).lower()}"


def build_facts(q, product, aliases):
    f = Facts()
    name = product.get("title", "").strip() or need("product name")
    topics = detect_topics(q)
    text = q.get("question_text", "")

    # ---- ingredients / allergens
    if topics & {"ingredients", "allergy"}:
        ing_raw = product.get("ingredient_list", "").strip()
        ingredients = split_ingredients(ing_raw)
        terms = extract_terms(q, name, aliases, topics)
        allergy = "allergy" in topics
        shown = ", ".join(d for d, _ in terms) or "the ingredient the shopper asked about"

        if not ing_raw:
            f.add(need(f"ingredient list for {name} (none on the product page), and whether it contains {shown}"))
        else:
            for display, key in terms:
                info = aliases.get(key, {})
                patterns = info.get("patterns", [key])
                matched = [i for i in ingredients
                           if any(re.search(rf"\b{re.escape(p)}", i.lower()) for p in patterns)]
                if info.get("family"):
                    if matched:
                        f.add(f"For {display}s: the ingredient list for {name} includes {', '.join(matched)}.")
                    else:
                        f.add(f"I don't see any common {display} ingredients in the ingredient list for {name}.")
                    f.review.append(f'Broad allergen term "{display}": confirm which ingredients count')
                elif matched:
                    line = f"Yes, {name} contains {display}: its ingredient list includes {', '.join(matched)}."
                    gloss = info.get("gloss")
                    if gloss and key not in matched[0].lower():
                        line += f" {matched[0]} is the botanical name for {gloss}."
                    f.add(line)
                else:
                    f.add(f"I don't see {display} in the ingredient list for {name}.")
                    if allergy and key not in aliases:
                        f.review.append(f'"{display}" is not in the alias table; it could be hidden under a '
                                        "different ingredient name. Check before sending")
            if not terms and allergy:
                f.add(need("which allergen the shopper has (not clear from their message)"))
            f.add(f"Full ingredient list for {name}: {ing_raw}", literal=ing_raw)

        if allergy:
            stmt = product.get("allergen_statement", "").strip()
            who = ", ".join(d for d, _ in terms) or "the shopper's allergen"
            if stmt and CROSS_RX.search(stmt):
                f.add(f'The allergen information for {name} says: "{stmt}"', literal=stmt)
            elif stmt:
                f.add(f'The allergen information for {name} says: "{stmt}"', literal=stmt)
                f.add(f"That statement does not say whether {name} is made somewhere with a chance of "
                      f"cross-contamination with {who}.")
                f.add(need(f"cross-contamination information for {who}"))
            else:
                f.add(need(f"allergen / cross-contamination information for {name}: is it made in a place "
                           f"with a chance of cross-contamination with {who}?"))
            f.review.append("Allergy question: check every statement before sending")

    # ---- usage
    if "usage" in topics:
        u = product.get("usage_instructions", "").strip()
        if u:
            f.add(f"Directions for {name}: {u}", literal=u)
        else:
            f.add(need(f"usage directions for {name}"))

    # ---- size / price
    if "size_price" in topics:
        size, price = product.get("size", "").strip(), money(product.get("price", ""))
        req = SIZE_RX.search(text)
        req_disp = f"{req.group(1)} {req.group(2).lower()}" if req else ""
        if not size and not price:
            f.add(need(f"size and price for {name}"))
        elif req and size and norm_size(req.group(0)) != norm_size(size):
            f.add(f"{name} is listed at {size}" + (f" for {price}." if price else "."))
            f.add(f"I don't see a {req_disp} size listed on its product page.")
            f.add(need(f"is a {req_disp} size of {name} available, and at what price?"))
        elif size and price:
            f.add(f"{name} is listed at {size} for {price}.")
        elif size:
            f.add(f"{name} comes in {size}.")
            f.add(need(f"price of {name}"))
        else:
            f.add(f"{name} is listed at {price}.")
            f.add(need(f"size of {name}"))

    # ---- age range
    if "age" in topics:
        pool = " ".join([product.get("description", ""), product.get("usage_instructions", ""),
                         product.get("allergen_statement", "")])
        hits = [s for s in sentences(pool) if AGE_RX.search(s)]
        if hits:
            f.add(f'The product page for {name} says: "{hits[0]}"', literal=hits[0])
        else:
            f.add(need(f"recommended age range for {name} (not on the product page)"))

    # ---- uses / general
    if "uses" in topics or not f.lines:
        desc = product.get("description", "").strip()
        if desc:
            f.add(f"About {name}: {desc}", literal=desc)
        else:
            f.add(need(f"description / uses for {name}"))

    return f


# --------------------------------------------------------------------------- drafting

def greeting(first):
    return f"Hi {first}," if first else "Hi there,"


def template_draft(first, name, facts):
    return "\n\n".join([greeting(first), f"Thanks for your question about the {name}.", *facts.lines,
                        "Let us know if there is anything else we can help with."])


def missing_product_draft(first, pid):
    return "\n\n".join([
        greeting(first),
        f"Thanks for your question about {need(f'product name: no product page found for product_id {pid}')}.",
        need("answer to the shopper's question (no product page data available)"),
        "Let us know if there is anything else we can help with.",
    ])


LLM_SYSTEM = (
    "You write short, warm customer-service replies for an online store. You are given FACTS. "
    "Use ONLY those facts. Never add product information, advice, medical or safety claims, "
    "or numbers that are not in the facts. Rules:\n"
    "- Mention the product by its exact name.\n"
    "- Include every fact. Copy ingredient lists and any text in double quotes EXACTLY, character for character.\n"
    "- Copy every [MERCHANT REQUIRED: ...] marker EXACTLY as written, in the spot where the missing "
    "information belongs. Never fill one in or remove it.\n"
    "- Do not claim anything is safe, hypoallergenic, free-from or risk-free.\n"
    "- Plain text only, no markdown. Start with a greeting using the shopper's first name if given. "
    "Do not add a signature."
)
FORBIDDEN = ["hypoallergenic", "guarantee", "100%", "completely safe", "totally safe", "no risk",
             "allergen-free", "allergen free", "free from", "free of"]


def call_openrouter(api_key, model, first, question, name, facts):
    user = (f"Shopper first name: {first or '(unknown)'}\nShopper's question: {question}\n"
            f"Product name: {name}\n\nFACTS:\n" + "\n".join(f"{i + 1}. {l}" for i, l in enumerate(facts.lines)))
    body = json.dumps({"model": model, "temperature": 0.2,
                       "messages": [{"role": "system", "content": LLM_SYSTEM},
                                    {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def validate(draft, name, question, facts):
    problems = []
    fact_text = " ".join(facts.lines)
    if name.lower() not in draft.lower():
        problems.append("product name missing")
    for lit in facts.literals:
        # must appear exactly, and not be extended or prefixed with extra list items
        rx = r"(?<![\w,])(?<!,\s)" + re.escape(lit) + r"(?![\w,;(])"
        if not re.search(rx, draft):
            problems.append(f"text not copied exactly: {lit[:40]}...")
    if sorted(PLACEHOLDER_RE.findall(draft)) != sorted(PLACEHOLDER_RE.findall(fact_text)):
        problems.append("MERCHANT REQUIRED markers changed")
    allowed = set(re.findall(r"\d+(?:\.\d+)?", fact_text + " " + question + " " + name))
    for n in re.findall(r"\d+(?:\.\d+)?", draft):
        if n not in allowed:
            problems.append(f"new number: {n}")
    low, fl = draft.lower(), fact_text.lower()
    for bad in FORBIDDEN:
        if bad in low and bad not in fl:
            problems.append(f'unsupported claim: "{bad}"')
    return problems


def make_draft(q, products, aliases, llm):
    first = q.get("shopper_first_name", "")
    pid = q.get("product_id", "").upper()
    base = {"question_id": q.get("question_id", ""), "product_id": pid, "shopper_first_name": first,
            "question_text": q.get("question_text", "")}
    product = products.get(pid)
    if not product:
        return {**base, "product_title": "", "draft_reply": missing_product_draft(first, pid),
                "review_flags": f"No product page found for {pid}", "source": "template"}

    name = product.get("title", "").strip()
    facts = build_facts(q, product, aliases)
    flags = list(dict.fromkeys(facts.review))
    reply, source = None, "template"
    if llm:
        try:
            cand = call_openrouter(llm["key"], llm["model"], first, base["question_text"], name, facts)
            problems = validate(cand, name, base["question_text"], facts)
            if problems:
                flags.append("AI draft rejected (" + "; ".join(problems[:3]) + "); used plain template")
            else:
                reply, source = cand, "ai"
        except Exception as exc:  # network, auth, bad response...
            flags.append(f"AI unavailable ({type(exc).__name__}); used plain template")
    if reply is None:
        reply = template_draft(first, name, facts)
    return {**base, "product_title": name, "draft_reply": reply,
            "review_flags": " | ".join(flags), "source": source}


# --------------------------------------------------------------------------- output

def status_of(d):
    if PLACEHOLDER_RE.search(d["draft_reply"]):
        return "NEEDS MERCHANT INPUT"
    return "REVIEW" if d["review_flags"] else "READY TO REVIEW"


def write_outputs(drafts):
    OUTPUT_DIR.mkdir(exist_ok=True)
    cols = ["question_id", "product_id", "product_title", "shopper_first_name", "question_text",
            "status", "review_flags", "draft_reply", "source"]
    with open(OUTPUT_DIR / "drafts.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for d in drafts:
            w.writerow({c: d.get(c, "") for c in cols})

    cards = []
    for d in drafts:
        body = html.escape(d["draft_reply"])
        body = PLACEHOLDER_RE.sub(lambda m: f"<mark>{m.group(0)}</mark>", body)
        cls = {"NEEDS MERCHANT INPUT": "need", "REVIEW": "rev"}.get(d["status"], "ok")
        flags = f'<p class="flags">{html.escape(d["review_flags"])}</p>' if d["review_flags"] else ""
        cards.append(
            f'<section class="card"><header><b>{html.escape(d["question_id"])}</b> · '
            f'{html.escape(d["product_title"] or d["product_id"])} · {html.escape(d["shopper_first_name"])}'
            f'<span class="badge {cls}">{d["status"]}</span></header>'
            f'<p class="q">Shopper: {html.escape(d["question_text"])}</p>{flags}'
            f'<pre>{body}</pre></section>')
    page = ("<!doctype html><meta charset=utf-8><title>Reply drafts</title><style>"
            "body{font:15px/1.5 system-ui,sans-serif;max-width:820px;margin:24px auto;padding:0 16px;background:#f6f6f4}"
            ".card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px 16px;margin:14px 0}"
            "header{display:flex;gap:6px;align-items:center}.badge{margin-left:auto;font-size:12px;padding:2px 8px;"
            "border-radius:10px}.ok{background:#dff3e3}.rev{background:#fff1c9}.need{background:#ffd9d6}"
            ".q{color:#555;font-style:italic}.flags{color:#8a4b00;font-size:13px}"
            "pre{white-space:pre-wrap;font:inherit;background:#fafafa;padding:10px;border-radius:6px}"
            "mark{background:#ffe066;padding:0 2px;font-weight:600}</style>"
            "<h1>Reply drafts</h1><p>Yellow = the merchant must fill this in before sending.</p>"
            + "".join(cards))
    (OUTPUT_DIR / "drafts.html").write_text(page, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Draft replies to Shopify Inbox shopper questions.")
    ap.add_argument("--products", default=str(DEFAULT_PRODUCTS), help="folder (or file) of product page CSVs")
    ap.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="folder (or file) of shopper question CSVs")
    ap.add_argument("--question-id", help="only draft this question id")
    ap.add_argument("--no-ai", action="store_true", help="skip OpenRouter; use plain template drafts")
    args = ap.parse_args()

    load_env(HERE / ".env")
    key, model = os.environ.get("OPENROUTER_API_KEY", ""), os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)
    llm = None if (args.no_ai or not key) else {"key": key, "model": model}

    products, aliases = load_products(args.products), load_aliases()
    questions = read_rows(args.questions)
    if args.question_id:
        questions = [q for q in questions if q.get("question_id") == args.question_id]

    drafts = []
    for q in questions:
        d = make_draft(q, products, aliases, llm)
        d["status"] = status_of(d)
        drafts.append(d)
    write_outputs(drafts)

    counts = {}
    for d in drafts:
        counts[d["status"]] = counts.get(d["status"], 0) + 1
    print(f"{len(drafts)} drafts written to {OUTPUT_DIR} (AI phrasing: {'on' if llm else 'off'})")
    for k, v in counts.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
