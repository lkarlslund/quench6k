#!/usr/bin/env python3
"""Mistral 5 Nano (NemoChonk) oracle requests: the oracle conversation kinds re-made for this model, thinking at
each reasoning effort, synthetic long contexts and synthetic images, rendered with mistral_common (>= 2.0, the
version the model's tekken.json v15 needs: 1.11 rejects its model_settings_builder).

Everything here is synthetic: the conversations are written for these fixtures, the long documents are generated
from a fixed seed (fictional towns, weather stations, inventory records and code), and the images are drawn
with PIL. Nothing comes from real conversations.

Writes, per fixture, <out>/<name>/request.json (OpenAI-style messages, tools, reasoning_effort, max_tokens; images
as file names next to it), prompt.json (the mistral_common prompt token ids) and image-N.npy (the preprocessed
CHW float32 images, as mistral_common resizes and normalizes them), plus <out>/images/*.png and
<out>/tokenizer-ids.json (text -> ids pairs for tokenizer tests).

    python -I tools/ref/mistral5_fixtures.py --tokenizer <checkpoint>/tekken.json --out out/mistral5/fixtures
"""
import argparse
import json
import pathlib
import random

import numpy as np

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

BAKERY = ("A bakery sells muffins for $3 each and cookies for $1.25 each. On Monday it sold 48 muffins and three times "
          "as many cookies. On Tuesday it sold 20% fewer muffins and 15 more cookies than on Monday. What was the total "
          "revenue over both days?")

DANISH_Q = ("Forklar kort, hvordan et folketingsvalg i Danmark foregår, og hvordan mandaterne bliver fordelt mellem "
            "partierne.")


def text_fixtures():
    """(name, request) for the short text conversations."""
    fx = []
    fx.append(("capital-short", {"messages": [
        {"role": "user", "content": "What is the capital of France? Answer briefly."}],
        "reasoning_effort": "low", "max_tokens": 128}))
    fx.append(("code", {"messages": [
        {"role": "user", "content": "Write a Python function that merges overlapping intervals given as a list of "
                                    "[start, end] pairs, then add three pytest test cases."}],
        "reasoning_effort": "low", "max_tokens": 768}))
    fx.append(("multiturn", {"messages": [
        {"role": "system", "content": "You are a concise assistant for a hardware team."},
        {"role": "user", "content": "What does HBM stand for?"},
        {"role": "assistant", "content": "High Bandwidth Memory."},
        {"role": "user", "content": "How does it differ from GDDR7 for a workstation GPU, in four bullet points?"}],
        "reasoning_effort": "low", "max_tokens": 512}))
    fx.append(("tool-call", {"messages": [
        {"role": "user", "content": "Is it warmer in Copenhagen or in Oslo right now? Use celsius."}],
        "tools": [WEATHER_TOOL], "reasoning_effort": "low", "max_tokens": 256}))
    fx.append(("tool-result", {"messages": [
        {"role": "user", "content": "Is it warmer in Copenhagen or in Oslo right now? Use celsius."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "Kq3mT8xZp", "type": "function",
             "function": {"name": "get_weather", "arguments": json.dumps({"city": "Copenhagen", "unit": "celsius"})}},
            {"id": "Rb7nW2yQe", "type": "function",
             "function": {"name": "get_weather", "arguments": json.dumps({"city": "Oslo", "unit": "celsius"})}}]},
        {"role": "tool", "tool_call_id": "Kq3mT8xZp", "name": "get_weather",
         "content": json.dumps({"city": "Copenhagen", "temperature": 7.5, "unit": "celsius", "sky": "overcast"})},
        {"role": "tool", "tool_call_id": "Rb7nW2yQe", "name": "get_weather",
         "content": json.dumps({"city": "Oslo", "temperature": -2.0, "unit": "celsius", "sky": "light snow"})}],
        "tools": [WEATHER_TOOL], "reasoning_effort": "low", "max_tokens": 256}))
    fx.append(("prose", {"messages": [
        {"role": "user", "content": "Write three short paragraphs about how lighthouses guided ships before "
                                    "satellite navigation: how they were built, how their lights worked, and what "
                                    "the keepers' days were like."}],
        "reasoning_effort": "low", "max_tokens": 512}))
    fx.append(("danish", {"messages": [{"role": "user", "content": DANISH_Q}],
                          "reasoning_effort": "low", "max_tokens": 512}))
    for effort in ("low", "high", "max", None):
        name = f"think-{effort or 'default'}"
        req = {"messages": [{"role": "user", "content": BAKERY}], "max_tokens": 1536}
        if effort:
            req["reasoning_effort"] = effort
        fx.append((name, req))
    return fx


# ---------------------------------------------------------------------------------------------------------------
# Synthetic long documents: a fictional regional archive (towns, weather stations, inventory, code, minutes) with
# a few facts that the closing question asks about, placed early, in the middle and late.

SYLL = ["var", "hol", "men", "dor", "ast", "kel", "bri", "san", "lun", "tor", "fen", "ral", "mir", "oss", "eld",
        "gra", "vin", "tal", "bur", "nes", "qua", "rho", "sel", "wyn", "zar", "lip", "cor", "dun", "hav", "ith"]
SUFFIX = ["holm", "by", "stad", "vik", "dal", "mark", "berg", "lund", "ford", "haven"]
ITEMS = ["copper wire", "lamp oil", "rye flour", "rope", "tar", "nails", "candles", "salted herring", "wool",
         "slate tiles", "lantern glass", "barley", "iron hinges", "linen", "beeswax", "pine planks"]
TRADES = ["cooper", "smith", "weaver", "miller", "chandler", "ropemaker", "glazier", "carpenter", "tanner"]
WEATHER = ["light rain", "fog", "clear skies", "overcast", "drizzle", "strong wind from the west", "sleet", "haze"]
VERBS = ["repaired", "inspected", "replaced", "painted", "measured", "recorded", "cleaned", "rebuilt"]
THINGS = ["the north pier", "the signal mast", "the grain store", "the ferry ramp", "the bell tower",
          "the drainage channel", "the school roof", "the harbour crane", "the lower bridge"]


def town_name(rng):
    return (rng.choice(SYLL) + rng.choice(SYLL)).capitalize() + rng.choice(SUFFIX)


def person(rng):
    first = rng.choice(["Asta", "Bror", "Cilla", "Dag", "Edda", "Frode", "Gunvor", "Halvar", "Ingrid", "Jens",
                        "Kaja", "Leif", "Maren", "Nils", "Oda", "Per", "Ragna", "Sune", "Tove", "Ulf"])
    return f"{first} {rng.choice(SYLL).capitalize()}{rng.choice(['sen', 'dottir', 'gaard', 'strom', 'lie'])}"


def para_minutes(rng, town):
    a, b = person(rng), person(rng)
    return (f"Minutes of the {town} harbour council, meeting {rng.randint(2, 48)}. {a} opened the meeting and noted "
            f"that {rng.choice(THINGS)} had been {rng.choice(VERBS)} since the last session at a cost of "
            f"{rng.randint(12, 900)} crowns. {b} asked whether the {rng.choice(TRADES)}s' guild would share the cost "
            f"of {rng.choice(THINGS)}, and the council agreed to revisit the question after the "
            f"{rng.choice(['spring', 'summer', 'autumn', 'winter'])} market. The weather during the week had been "
            f"{rng.choice(WEATHER)}, which delayed the delivery of {rng.choice(ITEMS)} by {rng.randint(1, 9)} days.")


def para_station(rng, town, day):
    t = round(rng.uniform(-9, 24), 1)
    return (f"Station log, {town}, day {day}: temperature {t} C at noon, {rng.choice(WEATHER)}, wind "
            f"{rng.randint(1, 19)} m/s, sea level {rng.randint(-40, 60)} cm against the gauge. Observer: "
            f"{person(rng)}.")


def para_inventory(rng, town):
    rows = [f"| {rng.choice(ITEMS)} | {rng.randint(1, 400)} | {rng.choice(TRADES)} | shelf {rng.randint(1, 60)} |"
            for _ in range(rng.randint(3, 6))]
    return f"Inventory of the {town} warehouse:\n\n| item | count | supplier | place |\n|---|---|---|---|\n" + \
        "\n".join(rows)


def para_code(rng):
    name = rng.choice(SYLL) + "_" + rng.choice(["total", "rate", "span", "load", "level", "count"])
    k = rng.randint(2, 9)
    return (f"```python\ndef {name}(records, factor={k}):\n    \"\"\"Sum the counts of the records whose level "
            f"exceeds the factor.\"\"\"\n    total = 0\n    for rec in records:\n        if rec['level'] > factor:\n"
            f"            total += rec['count'] * {rng.randint(1, 5)}\n    return total\n```")


def long_document(tok, target_tokens, seed):
    """A synthetic archive of about target_tokens tokens, with three facts (early, middle, late) and a question."""
    rng = random.Random(seed)
    towns = [town_name(rng) for _ in range(12)]
    vault_town, code = rng.choice(towns), f"{rng.randint(1000, 9999)}-{rng.choice(['ORCHID', 'TIDEMARK', 'LANTERN', 'FALCON'])}"
    keeper, keeper_town = person(rng), rng.choice(towns)
    ship, cargo = rng.choice(["Maren Lys", "Nordstjerne", "Graa Maage", "Solvind"]), rng.choice(ITEMS)
    facts = [
        f"Note for the archive: the access code for the {vault_town} records vault is {code}. It is changed only "
        f"when the archivist retires.",
        f"Appointment: {keeper} was named lighthouse keeper of {keeper_town} after the previous keeper moved "
        f"inland.",
        f"Shipping note: the schooner {ship} arrived late in the season carrying {cargo}, and her captain paid the "
        f"harbour dues in silver.",
    ]
    question = (f"\n\n---\n\nUsing only the archive above, answer three questions in one short line each: what is "
                f"the access code for the {vault_town} records vault, who was named lighthouse keeper of "
                f"{keeper_town}, and what cargo did the schooner {ship} carry?")
    paras, day, n_tok = [], 1, 0
    budget = target_tokens - 120
    while n_tok < budget:
        kind = rng.random()
        town = rng.choice(towns)
        if kind < 0.35:
            p = para_minutes(rng, town)
        elif kind < 0.65:
            p = " ".join(para_station(rng, town, day + i) for i in range(rng.randint(2, 5)))
            day += 5
        elif kind < 0.85:
            p = para_inventory(rng, town)
        else:
            p = para_code(rng)
        paras.append(p)
        n_tok += len(tok.instruct_tokenizer.tokenizer.encode(p, bos=False, eos=False)) + 1
    for frac, fact in zip((0.15, 0.5, 0.85), facts):
        paras.insert(int(len(paras) * frac), fact)
    doc = "# Regional archive, harbour districts\n\n" + "\n\n".join(paras) + question
    answer = {"code": code, "keeper": keeper, "cargo": cargo}
    return doc, answer


# ---------------------------------------------------------------------------------------------------------------
# Synthetic images.

def font(size):
    from PIL import ImageFont
    return ImageFont.load_default(size=size)


def img_shapes(path):
    """640 x 480 (no resize; the token grid rounds up to 644 x 504): coloured shapes on white."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([40, 60, 220, 220], fill=(220, 40, 40))
    d.ellipse([280, 80, 440, 240], fill=(40, 90, 220))
    d.polygon([(520, 60), (600, 230), (440, 230)], fill=(30, 170, 60))
    d.rectangle([90, 300, 560, 420], outline=(0, 0, 0), width=6)
    d.text((120, 335), "QUENCH 42", fill=(0, 0, 0), font=font(56))
    im.save(path)


def img_chart(path):
    """1540 x 1036: exactly the maximum width (55 x 28 px), a bar chart with labels."""
    from PIL import Image, ImageDraw
    rng = random.Random(7)
    im = Image.new("RGB", (1540, 1036), (250, 250, 245))
    d = ImageDraw.Draw(im)
    d.text((60, 30), "Ferry passengers per month, Varnholm line", fill=(20, 20, 20), font=font(44))
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    vals = [rng.randint(120, 900) for _ in months]
    vals[6] = 980  # July is the peak
    x0, y0, h = 120, 940, 760
    d.line([x0, y0, 1500, y0], fill=(0, 0, 0), width=3)
    d.line([x0, y0, x0, y0 - h - 20], fill=(0, 0, 0), width=3)
    for i, (m, v) in enumerate(zip(months, vals)):
        x = x0 + 30 + i * 112
        d.rectangle([x, y0 - int(v / 1000 * h), x + 70, y0], fill=(60, 110, 180) if i != 6 else (200, 80, 40))
        d.text((x + 8, y0 + 12), m, fill=(0, 0, 0), font=font(30))
        d.text((x, y0 - int(v / 1000 * h) - 38), str(v), fill=(0, 0, 0), font=font(28))
    im.save(path)


def img_receipt(path):
    """700 x 2400: taller than 1540, so it is resized (to 449 x 1540, then to the 476 x 1540 token grid)."""
    from PIL import Image, ImageDraw
    rng = random.Random(11)
    im = Image.new("RGB", (700, 2400), "white")
    d = ImageDraw.Draw(im)
    d.text((60, 50), "HARBOUR STORE", fill=(0, 0, 0), font=font(72))
    d.text((60, 150), "Receipt no. 0417", fill=(0, 0, 0), font=font(44))
    y, total = 280, 0.0
    for item in ["Rope 20 m", "Lamp oil 2 l", "Candles x6", "Nails 1 kg", "Linen 3 m", "Beeswax", "Tar 5 l",
                 "Rye flour 10 kg", "Lantern glass", "Iron hinges x4", "Wool 2 kg", "Slate tiles x12"]:
        price = rng.randint(15, 240) + rng.choice([0, 0.5, 0.25, 0.75])
        total += price
        d.text((60, y), item, fill=(0, 0, 0), font=font(48))
        d.text((480, y), f"{price:7.2f}", fill=(0, 0, 0), font=font(48))
        y += 150
    d.line([60, y, 640, y], fill=(0, 0, 0), width=4)
    d.text((60, y + 30), "TOTAL", fill=(0, 0, 0), font=font(60))
    d.text((440, y + 30), f"{total:8.2f}", fill=(0, 0, 0), font=font(60))
    im.save(path)
    return round(total, 2)


def img_digit(path):
    """180 x 120: a small image (7 x 5 tokens), one large digit."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (180, 120), (255, 240, 200))
    d = ImageDraw.Draw(im)
    d.text((60, 10), "7", fill=(10, 10, 120), font=font(96))
    im.save(path)


def image_fixtures(img_dir):
    img_dir.mkdir(parents=True, exist_ok=True)
    img_shapes(img_dir / "shapes.png")
    img_chart(img_dir / "chart.png")
    total = img_receipt(img_dir / "receipt.png")
    img_digit(img_dir / "digit.png")

    def ask(text, *images, max_tokens=384):
        content = [{"type": "image", "file": f} for f in images] + [{"type": "text", "text": text}]
        return {"messages": [{"role": "user", "content": content}], "reasoning_effort": "low",
                "max_tokens": max_tokens}

    return [
        ("vision-shapes", ask("Describe the shapes and their colours, and read the text in the box.", "shapes.png")),
        ("vision-chart", ask("Which month has the most passengers, and roughly how many? Then list the three "
                             "quietest months.", "chart.png")),
        ("vision-receipt", ask("Read the receipt: list the items with their prices and give the total.",
                               "receipt.png", max_tokens=512)),
        ("vision-multi", ask("Here are two images. What digit does the second image show, and what colour is the "
                             "circle in the first one?", "shapes.png", "digit.png")),
    ], {"receipt_total": total}


# ---------------------------------------------------------------------------------------------------------------

def to_openai(req, img_dir):
    """The request with image files as base64 data URLs (what both mistral_common and vLLM take)."""
    import base64
    msgs = []
    for m in req["messages"]:
        if isinstance(m.get("content"), list):
            parts = []
            for c in m["content"]:
                if c["type"] == "image":
                    b64 = base64.b64encode((img_dir / c["file"]).read_bytes()).decode()
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                else:
                    parts.append(c)
            m = {**m, "content": parts}
        msgs.append(m)
    return msgs


def render(tok, req, img_dir):
    kw = {}
    if req.get("tools"):
        kw["tools"] = req["tools"]
    if req.get("reasoning_effort"):
        kw["reasoning_effort"] = req["reasoning_effort"]
    r = ChatCompletionRequest.from_openai(messages=to_openai(req, img_dir), **kw)
    enc = tok.encode_chat_completion(r)
    return enc.tokens, list(enc.images or [])


TOKENIZER_TEXTS = [
    "Hello, world!", "The capital of France is Paris.", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\n\n",
    "Numbers: 1 12 123 1234 12345 1234567", "3.14159 2,718 -42 +7 1e-5", "København, Århus og Ålborg", "Ærø ø å æ",
    "Grüße aus Köln", "naïve café résumé", "日本語のテキスト", "中文文本测试", "한국어 텍스트", "Привет, мир", "مرحبا بالعالم",
    "emoji 🙂👍🏽🚀", "def f(x):\n    return x * 2\n", "if (a && b) { c++; }", "<html><body>hi</body></html>",
    "[INST] is plain text here", "[THINK] not a control token in text [/THINK]", "<s></s> literal", "a" * 64,
    "\u00a0non-breaking\u2009thin", "snake_case CamelCase kebab-case", "https://example.com/path?q=1&r=2",
    "user@example.org", "C:\\Windows\\path", "x" * 7 + " " + "y" * 9, "ÅÄÖ åäö", "Ελληνικά", "עברית", "हिन्दी",
    "\r\nwindows line\r\n", "  \n  \n", "!!!???...", "{\"key\": [1, 2, 3]}", "SELECT * FROM t WHERE id = 7;",
    "It's a dog's life; isn't it?", "’curly’ “quotes”", "—dash–en", "ﬁ ligature", "Ⅻ roman", "½ ¾ ⅓",
    "tool_call get_weather", "Mistral 5 Nano", "", " ", "\n",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="the checkpoint's tekken.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = MistralTokenizer.from_file(args.tokenizer)
    out = pathlib.Path(args.out)
    img_dir = out / "images"
    fixtures = text_fixtures()
    extra = {}
    for target, seed in ((6000, 6), (24000, 24), (100000, 100)):
        doc, answer = long_document(tok, target, seed)
        name = f"long-{target // 1000}k"
        fixtures.append((name, {"messages": [{"role": "user", "content": doc}], "reasoning_effort": "low",
                                "max_tokens": 256}))
        extra[name] = answer
    vis, vinfo = image_fixtures(img_dir)
    fixtures += vis
    extra.update(vinfo)
    for name, req in fixtures:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        ids, images = render(tok, req, img_dir)
        shapes = [list(im.shape) for im in images]
        for i, im in enumerate(images):  # the preprocessed CHW arrays the vision tower reads
            np.save(d / f"image-{i}.npy", np.asarray(im, dtype=np.float32))
        (d / "request.json").write_text(json.dumps({"name": name, **req}, ensure_ascii=False, indent=1) + "\n")
        (d / "prompt.json").write_text(json.dumps({"renderer": "mistral_common", "prompt_ids": ids,
                                                    "image_shapes": shapes}) + "\n")
        print(f"{name:16s} prompt {len(ids):7d} tokens" + (f", images {shapes}" if shapes else ""))
    raw = tok.instruct_tokenizer.tokenizer
    pairs = [{"text": t, "ids": raw.encode(t, bos=False, eos=False)} for t in TOKENIZER_TEXTS]
    (out / "tokenizer-ids.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=0) + "\n")
    (out / "answers.json").write_text(json.dumps(extra, indent=1) + "\n")


if __name__ == "__main__":
    main()
