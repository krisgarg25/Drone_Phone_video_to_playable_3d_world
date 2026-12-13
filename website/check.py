#!/usr/bin/env python3
"""Check a built site before it is deployed. Exits non-zero on any problem.

    python website/build.py && python website/check.py [_site]

Every page: one <h1>, a unique <title> and description (description <= 160 chars),
a canonical URL on the site's own host, JSON-LD that parses, and every internal
link, image, script and stylesheet resolving to a file in the build.
"""
import json
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from content import BASE  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "_site"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs, self.h1, self.title, self.desc, self.canon, self.ld = [], 0, "", None, None, []
        self._in_title = self._in_ld = False
        self._buf = ""

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for k in ("href", "src", "poster"):
            if a.get(k):
                self.refs.append(a[k])
        if a.get("srcset"):
            self.refs += [s.strip().split(" ")[0] for s in a["srcset"].split(",")]
        if tag == "h1":
            self.h1 += 1
        if tag == "title":
            self._in_title = True
        if tag == "meta" and a.get("name") == "description":
            self.desc = a.get("content", "")
        if tag == "link" and a.get("rel") == "canonical":
            self.canon = a.get("href")
        if tag == "script" and a.get("type") == "application/ld+json":
            self._in_ld, self._buf = True, ""

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag == "script" and self._in_ld:
            self.ld.append(self._buf)
            self._in_ld = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._in_ld:
            self._buf += data


def resolve(ref):
    parts = urlsplit(ref)
    if parts.scheme or ref.startswith("//") or ref.startswith(("mailto:", "#", "?")):
        return None
    path = parts.path
    if not path.startswith("/"):
        return None
    target = OUT / path.lstrip("/")
    if path.endswith("/"):
        target = target / "index.html"
    return target


def main():
    problems, titles, descs = [], {}, {}
    pages = sorted(OUT.rglob("*.html"))
    for f in pages:
        rel = "/" + f.relative_to(OUT).as_posix().replace("index.html", "")
        if f.name.startswith(("google", "yandex_")) and f.stat().st_size < 400:
            continue  # search-engine verification stubs
        p = Page()
        p.feed(f.read_text(encoding="utf-8"))
        is404 = f.name == "404.html"
        if p.h1 != 1:
            problems.append(f"{rel}: {p.h1} <h1> elements")
        if not is404:
            if p.canon != BASE + rel:
                problems.append(f"{rel}: canonical {p.canon!r}")
            if not p.desc or len(p.desc) > 160:
                problems.append(f"{rel}: description length {len(p.desc or '')}")
            if p.title in titles:
                problems.append(f"{rel}: title duplicates {titles[p.title]}")
            if p.desc in descs:
                problems.append(f"{rel}: description duplicates {descs[p.desc]}")
            titles[p.title], descs[p.desc] = rel, rel
            if not p.ld:
                problems.append(f"{rel}: no JSON-LD")
        for block in p.ld:
            try:
                json.loads(block)
            except ValueError as e:
                problems.append(f"{rel}: JSON-LD does not parse ({e})")
        for ref in p.refs:
            t = resolve(ref)
            if t is not None and not t.exists():
                problems.append(f"{rel}: broken link {ref}")
    for name in ("robots.txt", "sitemap.xml", "llms.txt", "favicon.ico", "manifest.webmanifest"):
        if not (OUT / name).exists():
            problems.append(f"missing /{name}")
    sm = (OUT / "sitemap.xml").read_text(encoding="utf-8") if (OUT / "sitemap.xml").exists() else ""
    for rel in titles.values():
        if f"<loc>{BASE}{rel}</loc>" not in sm:
            problems.append(f"{rel}: not in sitemap.xml")
    for msg in problems:
        print("FAIL", msg)
    print(f"{len(pages)} HTML files checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
