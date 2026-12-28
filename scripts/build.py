"""Generate the README tables, references.bib and the taxonomy figure.

    python scripts/build.py           write the generated files
    python scripts/build.py --check   fail if any generated file is out of date
"""

import csv
import re
import sys
import unicodedata
from html import escape
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RES_COLUMNS = [
    "refcoco_val", "refcoco_testA", "refcoco_testB",
    "refcoco+_val", "refcoco+_testA", "refcoco+_testB",
    "refcocog_val", "refcocog_test",
]


def rows(name):
    with open(ROOT / "data" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paper_url(p):
    return f"https://arxiv.org/abs/{p['arxiv']}" if "arxiv" in p else p["url"]


def venue(p):
    return f"{p['venue']} {p['year']}"


def table(header, body, align=None):
    align = align or [":--"] * len(header)
    lines = [header, align, *body]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def code_cell(p):
    if "code" in p:
        slug = p["code"].removeprefix("https://github.com/")
        return (
            f"[![stars](https://img.shields.io/github/stars/{slug}"
            f"?style=flat&logo=github&label=code)]({p['code']})"
        )
    if "project" in p:
        return f"[project page]({p['project']})"
    if "repo_without_code" in p:
        return f"[repo]({p['repo_without_code']}) (no code yet)"
    return "–"


def methods_block(data):
    parts = []
    for c in data["methods"]:
        body = [
            [f"**{p['name']}**", f"[{escape(p['title'], quote=False)}]({paper_url(p)})", venue(p), code_cell(p), p["summary"]]
            for p in c["papers"]
        ]
        parts.append(
            f"### {c['title']}\n\n{c['blurb']} *(Survey Section {c['section']})*\n\n"
            + table(["Method", "Paper", "Venue", "Code&nbsp;(GitHub&nbsp;stars)", "Key idea"], body)
        )
    return "\n\n".join(parts)


def datasets_block(data):
    body = [
        [f"**[{p['name']}]({p['data']})**", group["task"], f"[{venue(p)}]({paper_url(p)})", p["summary"]]
        for group in data["datasets"]
        for p in group["items"]
    ]
    return table(["Dataset", "Task", "Paper", "What it contains"], body)


def background_block(data):
    return "\n".join(
        f"- **{g['group']}:** " + ", ".join(f"[{p['name']}]({paper_url(p)})" for p in g["items"])
        for g in data["background"]
    )


def bold_best(records, columns, skip=lambda record, column: False):
    best = {
        c: max((float(r[c]) for r in records if r[c] and not skip(r, c)), default=None)
        for c in columns
    }

    def cell(record, column):
        value = record[column]
        if not value:
            return "–"
        if skip(record, column):
            return value
        return f"**{value}**" if float(value) == best[column] else value

    return cell


def res_table(name, first_header, links=None):
    records = rows(name)
    is_giou = lambda r, c: "gIoU" in (r.get("note") or "")
    cell = bold_best(records, RES_COLUMNS, skip=is_giou)
    body = [
        [(links or {}).get(r["method"], r["method"]) + ("&nbsp;†" if is_giou(r, None) else ""), r["base_model"]]
        + [cell(r, c) for c in RES_COLUMNS]
        for r in records
    ]
    header = [
        "Method", first_header, "RefCOCO val", "testA", "testB",
        "RefCOCO+ val", "testA", "testB", "RefCOCOg val", "test",
    ]
    return table(header, body, [":--", ":--"] + ["--:"] * 8)


def reasonseg_block():
    records = rows("reasonseg.csv")
    columns = ["val_giou", "val_ciou", "test_giou", "test_ciou"]
    cell = bold_best(records, columns)
    body = [
        [r["method"], r["variant"].replace(";", ",")] + [cell(r, c) for c in columns]
        for r in records
    ]
    header = ["Method", "Variant", "val gIoU", "val cIoU", "test gIoU", "test cIoU"]
    return table(header, body, [":--", ":--"] + ["--:"] * 4)


def all_papers(data):
    for c in data["methods"]:
        yield from c["papers"]
    yield from data["pre_llm_baselines"]
    for group in data["datasets"] + data["background"]:
        yield from (p for p in group["items"] if "same_as" not in p)


def bib_key(p):
    ascii_name = unicodedata.normalize("NFKD", p.get("key", p["name"])).encode("ascii", "ignore").decode()
    ascii_name = ascii_name.replace("+", "p")
    return re.sub(r"[^a-z0-9]", "", ascii_name.lower()) + str(p["year"])


def bibtex(data):
    entries, seen = [], set()
    for p in all_papers(data):
        key = bib_key(p)
        if key in seen:
            raise SystemExit(f"duplicate BibTeX key: {key}")
        seen.add(key)
        title = re.sub(r"([&%#_])", r"\\\1", p["title"])
        fields = [("title", "{" + title + "}"), ("author", " and ".join(p["authors"])), ("year", str(p["year"]))]
        if p["venue"] == "arXiv":
            kind = "misc"
        elif p["venue"] == "Blog":
            kind = "misc"
        elif p["venue"] in {"TPAMI", "IJCV", "National Science Review"}:
            kind = "article"
            fields.append(("journal", p["venue"]))
        else:
            kind = "inproceedings"
            fields.append(("booktitle", p["venue"]))
        if "arxiv" in p:
            fields += [("eprint", p["arxiv"]), ("archivePrefix", "arXiv")]
        else:
            fields.append(("url", p["url"]))
        entries.append(f"@{kind}{{{key},\n" + "".join(f"  {k} = {{{v}}},\n" for k, v in fields) + "}")
    return "% Generated by scripts/build.py from data/papers.yaml\n\n" + "\n\n".join(entries) + "\n"


def wrap(text, limit):
    lines = [""]
    for word in text.split():
        if lines[-1] and len(lines[-1]) + 1 + len(word) > limit:
            lines.append("")
        lines[-1] = (lines[-1] + " " + word).strip()
    return lines


def taxonomy_svg(data):
    columns = data["methods"]
    card_w, gap, margin, top = 212, 16, 24, 104
    longest = max(len(c["papers"]) for c in columns)
    card_h = 92 + longest * 34 + 6
    width = margin * 2 + len(columns) * card_w + (len(columns) - 1) * gap
    height = top + card_h + margin
    total = sum(len(c["papers"]) for c in columns)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
        'aria-label="Taxonomy of LLM-based visual segmentation methods">',
        f'<rect width="{width}" height="{height}" rx="16" fill="#F8FAFC"/>',
        f'<text x="{width / 2}" y="46" text-anchor="middle" font-size="26" font-weight="700" fill="#0F172A">'
        "From Words to Pixels: LLMs in Visual Segmentation</text>",
        f'<text x="{width / 2}" y="76" text-anchor="middle" font-size="15" fill="#475569">'
        f"{total} methods in five families, following the taxonomy of the ACL 2026 survey</text>",
    ]
    for i, c in enumerate(columns):
        x = margin + i * (card_w + gap)
        out.append(f'<rect x="{x}" y="{top}" width="{card_w}" height="{card_h}" rx="12" fill="#FFFFFF" stroke="#E2E8F0"/>')
        out.append(
            f'<path d="M{x} {top + 72}V{top + 12}a12 12 0 0 1 12 -12H{x + card_w - 12}a12 12 0 0 1 12 12V{top + 72}Z" '
            f'fill="{c["color"]}"/>'
        )
        title = c["title"].replace("Referring Expression Segmentation", "RES")
        lines = wrap(title, 22)
        y = top + 42 - (len(lines) - 1) * 10
        for n, line in enumerate(lines):
            out.append(
                f'<text x="{x + card_w / 2}" y="{y + n * 20}" text-anchor="middle" font-size="16" '
                f'font-weight="600" fill="#FFFFFF">{escape(line)}</text>'
            )
        for n, p in enumerate(c["papers"]):
            cy = top + 86 + n * 34
            out.append(
                f'<rect x="{x + 12}" y="{cy}" width="{card_w - 24}" height="28" rx="7" fill="{c["color"]}" fill-opacity="0.08"/>'
            )
            out.append(f'<text x="{x + 24}" y="{cy + 19}" font-size="14" font-weight="600" fill="#0F172A">{escape(p["name"])}</text>')
            out.append(
                f'<text x="{x + card_w - 24}" y="{cy + 19}" text-anchor="end" font-size="12" fill="#64748B">{p["year"]}</text>'
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def fill(readme, blocks):
    for name, content in blocks.items():
        pattern = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.S)
        readme, count = pattern.subn(lambda m: m[1] + content + "\n" + m[2], readme)
        if count != 1:
            raise SystemExit(f"README.md must contain exactly one '{name}' block, found {count}")
    return readme


def main():
    data = yaml.safe_load((ROOT / "data/papers.yaml").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    baseline_links = {
        p["name"]: f"[{p['name']}]({paper_url(p)}) ([code]({p['code']}))" for p in data["pre_llm_baselines"]
    }
    outputs = {
        "README.md": fill(readme, {
            "methods": methods_block(data),
            "reasonseg": reasonseg_block(),
            "res": res_table("res_ciou.csv", "Base model"),
            "res-pre-llm": res_table("res_ciou_pre_llm.csv", "Backbone", baseline_links),
            "datasets": datasets_block(data),
            "background": background_block(data),
        }),
        "references.bib": bibtex(data),
        "assets/taxonomy.svg": taxonomy_svg(data),
    }
    stale = []
    for name, content in outputs.items():
        path = ROOT / name
        if path.exists() and path.read_text(encoding="utf-8") == content:
            continue
        stale.append(name)
        if "--check" not in sys.argv:
            path.write_text(content, encoding="utf-8")
    if "--check" in sys.argv and stale:
        raise SystemExit(f"out of date: {', '.join(stale)}. Run: python scripts/build.py")
    print("up to date" if not stale else f"wrote {', '.join(stale)}")


if __name__ == "__main__":
    main()
