#!/usr/bin/env python3
"""Build videoto3d.krisgarg.in into a static folder (default: _site/).

Standard library only, so the Pages workflow can run it on a bare runner:

    python website/build.py            # writes _site/
    python website/build.py --out DIR

Pictures and share cards are made once, locally, by website/make_assets.py (Pillow)
and committed under website/static/. The demo film is copied from docs/media/demo.mp4.
"""
import argparse
import hashlib
import html
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content as C  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "website" / "static"
BASE = C.BASE
INDEXNOW_KEY = "c5ccc0ee8b0b17ee4648ccb0abee743c"
PUBLISHED = C.LAUNCH + "T09:00:00+05:30"
PERSON_ID = BASE + "/#kris"
SITE_ID = BASE + "/#website"
SOFT_ID = BASE + "/#software"
SRC_ID = BASE + "/#source"
VIDEO_ID = BASE + "/demo/#video"
DESCRIPTION = ("Open-source pipeline that turns one drone or phone video into a walkable 3D Gaussian Splatting world "
               "with metric scale, gravity, a collision mesh and an automated world gate, plus a console to measure, "
               "inspect and plan on the scan.")

NAV = [("/demo/", "Demo"), ("/how-it-works/", "How it works"), ("/ground-control-station/", "Ground Control"),
       ("/applications/", "Applications"), ("/results/", "Results"), ("/install/", "Install"), ("/faq/", "FAQ")]

esc = html.escape


def h(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()[:10]


def url(path):
    return BASE + path


def full_title(t):
    s = f"{t} | {C.SITE_NAME}"
    return s if len(s) <= 65 and C.SITE_NAME not in t else t


# ---------------------------------------------------------------------------
# Structured data
# ---------------------------------------------------------------------------
PERSON = {"@type": "Person", "@id": PERSON_ID, "name": "Kris Garg", "url": C.GITHUB_USER,
          "sameAs": [C.GITHUB_USER, C.YT_CHANNEL]}
WEBSITE = {"@type": "WebSite", "@id": SITE_ID, "url": BASE + "/", "name": C.SITE_NAME,
           "alternateName": ["videoto3d", "Drone / Phone Video to Walkable 3D World"],
           "description": DESCRIPTION, "inLanguage": "en", "publisher": {"@id": PERSON_ID}}


def image_node(key, caption):
    w, hgt = C.IMAGES[key][2], C.IMAGES[key][3]
    big, bh = C.dims(key)
    u = url(C.src(key, "jpg"))
    return {"@type": "ImageObject", "@id": u, "url": u, "contentUrl": u, "width": big, "height": bh,
            "caption": caption, "creator": {"@id": PERSON_ID}, "creditText": "Kris Garg, Video to 3D",
            "copyrightNotice": "© 2026 Kris Garg. MIT License.",
            "license": C.REPO + "/blob/main/LICENSE", "acquireLicensePage": url("/about/#license")}


def software(full):
    if not full:
        return {"@id": SOFT_ID}
    return {
        "@type": "SoftwareApplication", "@id": SOFT_ID, "name": C.SITE_NAME,
        "alternateName": ["Drone / Phone Video → Walkable 3D World", "Drone_Phone_video_to_playable_3d_world"],
        "description": DESCRIPTION, "url": BASE + "/",
        "applicationCategory": "MultimediaApplication",
        "applicationSubCategory": "3D reconstruction, 3D Gaussian Splatting and drone photogrammetry",
        "operatingSystem": "Windows 10, Windows 11",
        "softwareRequirements": "NVIDIA GPU with CUDA 12.4; Python 3.12 and 3.10; Node.js 18+; Git LFS",
        "memoryRequirements": "Developed and measured on a 6 GB GPU (RTX 3050 laptop)",
        "downloadUrl": C.REPO + "/archive/refs/heads/main.zip", "installUrl": url("/install/"),
        "license": "https://opensource.org/licenses/MIT", "isAccessibleForFree": True,
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "author": {"@id": PERSON_ID}, "publisher": {"@id": PERSON_ID},
        "screenshot": [url(C.src(k, "jpg")) for k in ("explore", "measure", "inspect", "mission", "plan", "walk")],
        "featureList": [
            "COLMAP structure-from-motion with rescue strategies", "3D Gaussian Splatting training with gsplat on CUDA",
            "VRAM-aware training budget for 6 GB GPUs", "Gravity and metric scale from GPS, flight speed or camera height",
            "Voxel collision mesh and walkable ground surface", "Automated 14-check world gate",
            "Headless walk test with ground contact logging", "PlayCanvas browser viewer: walk, drone flight, first person, VR",
            "Ground Control Station: explore, measure, inspect, operations, twin, plan, mission, place, walk",
            "Survey lane: LAS, GeoTIFF, OBJ, PLY, glTF and FBX deliverables",
            "Phone capture page with AR pose priors"],
        "video": {"@id": VIDEO_ID},
        "sameAs": [C.REPO],
    }


SOURCE = {"@type": "SoftwareSourceCode", "@id": SRC_ID, "name": "Drone_Phone_video_to_playable_3d_world",
          "description": DESCRIPTION, "codeRepository": C.REPO, "programmingLanguage": ["Python", "TypeScript", "JavaScript"],
          "runtimePlatform": "Windows 10/11, NVIDIA CUDA 12.4", "license": "https://opensource.org/licenses/MIT",
          "author": {"@id": PERSON_ID}, "targetProduct": {"@id": SOFT_ID}}


def video_node():
    clips = []
    for i, (s, n, d) in enumerate(C.CHAPTERS):
        end = C.CHAPTERS[i + 1][0] if i + 1 < len(C.CHAPTERS) else C.VIDEO_SECONDS
        clips.append({"@type": "Clip", "name": n, "startOffset": s, "endOffset": end, "url": url(f"/demo/?t={s}")})
    return {
        "@type": "VideoObject", "@id": VIDEO_ID, "name": C.VIDEO_TITLE,
        "description": ("A 12-second drone clip becomes a 3D world you can explore, measure, inspect, flood, plan on and "
                        "walk, built with COLMAP and 3D Gaussian Splatting on one laptop GPU. The last minute shows each "
                        "pipeline step: keyframes, camera solve, training, collision surface and the real-versus-render check."),
        "thumbnailUrl": [url(C.src("poster", "jpg")), f"https://i.ytimg.com/vi/{C.YT_ID}/maxresdefault.jpg"],
        "uploadDate": C.VIDEO_UPLOADED, "duration": "PT4M40S",
        "contentUrl": url(C.VIDEO_FILE), "embedUrl": f"https://www.youtube.com/embed/{C.YT_ID}",
        "url": url("/demo/"), "inLanguage": "en", "width": 1280, "height": 720,
        "author": {"@id": PERSON_ID}, "publisher": {"@id": PERSON_ID},
        "about": {"@id": SOFT_ID}, "hasPart": clips,
        "keywords": "drone video to 3D model, 3D Gaussian Splatting, COLMAP, photogrammetry, digital twin, walkable 3D world",
    }


def strip(s):
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def graph(p):
    u = url(p["path"])
    nodes = [WEBSITE, PERSON]
    img_cap = {"poster": "A real drone video frame beside a 3D Gaussian Splatting render of the same view"}.get(p["image"], strip(p["title"]))
    imgn = image_node(p["image"], img_cap)
    nodes.append(imgn)
    kind = p["kind"]
    page = {"@type": kind if kind != "TechArticle" else "WebPage", "@id": u + "#webpage", "url": u,
            "name": p["title"], "description": p["desc"], "isPartOf": {"@id": SITE_ID}, "about": {"@id": SOFT_ID},
            "primaryImageOfPage": {"@id": imgn["@id"]}, "image": {"@id": imgn["@id"]}, "inLanguage": "en",
            "datePublished": PUBLISHED, "dateModified": p["updated"] + "T09:00:00+05:30", "author": {"@id": PERSON_ID}}
    if p["crumbs"]:
        page["breadcrumb"] = {"@id": u + "#breadcrumb"}
        items = [("Home", "/")] + p["crumbs"]
        nodes.append({"@type": "BreadcrumbList", "@id": u + "#breadcrumb", "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": n, "item": url(pp)} for i, (n, pp) in enumerate(items)]})
    if p["path"] == "/":
        nodes += [software(True), SOURCE]
    elif p["path"] == "/install/":
        nodes.append(software(True))
        nodes.append({"@type": "HowTo", "@id": u + "#howto", "name": "Install Video to 3D and turn your first video into a 3D world",
                      "description": p["desc"], "tool": [{"@type": "HowToTool", "name": n} for n in
                                                         ("Windows 10 or 11", "NVIDIA GPU with CUDA 12.4", "Python 3.12 and 3.10", "Node.js 18+", "Git with Git LFS")],
                      "step": [{"@type": "HowToStep", "position": i + 1, "name": n, "text": t, "url": u + "#" + a} for i, (a, n, t) in enumerate([
                          ("clone", "Clone and pull LFS", "Clone the repository and run git lfs pull so COLMAP's CUDA provider is present."),
                          ("bootstrap", "Bootstrap", "Run python scripts/bootstrap.py --with-train to create both Python environments, the collider tool and the walk-test browser."),
                          ("doctor", "Check the toolchain", "Run pipeline.py doctor and apply any fix it names."),
                          ("run", "Run your first video", "Put a video at videos/myscene/clip.mp4 and run pipeline.py run myscene."),
                          ("view", "Walk it", "Run pipeline.py view myscene to open the walkable viewer.")])]})
    if p["path"] == "/demo/":
        page["mainEntity"] = {"@id": VIDEO_ID}
        page["video"] = {"@id": VIDEO_ID}
        nodes.append(video_node())
    if kind == "TechArticle":
        nodes.append({"@type": "TechArticle", "@id": u + "#article", "headline": p["title"][:110], "description": p["desc"],
                      "image": [imgn["@id"], url(f"/assets/cards/{p['card']}.jpg")], "author": {"@id": PERSON_ID},
                      "publisher": {"@id": PERSON_ID}, "datePublished": PUBLISHED, "dateModified": page["dateModified"],
                      "mainEntityOfPage": {"@id": u + "#webpage"}, "about": {"@id": SOFT_ID}, "inLanguage": "en"})
    if kind == "FAQPage":
        page["mainEntity"] = [{"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": strip(a)}}
                              for _, q, a in C.FAQ]
    if kind == "CollectionPage":
        page["mainEntity"] = {"@type": "ItemList", "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": a["name"], "url": url(f"/applications/{a['slug']}/")}
            for i, a in enumerate(C.APPS)]}
    nodes.insert(2, page)
    return {"@context": "https://schema.org", "@graph": nodes}


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def header(path):
    def cur(href):
        return ' aria-current="page"' if (href == path or (href != "/" and path.startswith(href))) else ""
    links = "".join(f'<a href="{a}"{cur(a)}>{esc(n)}</a>' for a, n in NAV)
    return f"""<a class="skip" href="#main">Skip to content</a>
<header class="top"><div class="wrap">
  <a class="brand" href="/"><img src="/assets/icon.svg" width="28" height="28" alt="">{C.SITE_NAME}</a>
  <nav class="nav" aria-label="Main">{links}<a class="gh" href="{C.REPO}">{C.GH_ICON}GitHub</a></nav>
  <details class="menu"><summary>Menu</summary><nav aria-label="Mobile">{links}<a href="{C.REPO}">GitHub</a></nav></details>
</div></header>"""


def crumbs(p):
    if not p["crumbs"]:
        return ""
    items = [("Home", "/")] + p["crumbs"]
    lis = "".join(f'<li><a href="{pp}">{esc(n)}</a></li>' if i < len(items) - 1 else f'<li aria-current="page">{esc(n)}</li>'
                  for i, (n, pp) in enumerate(items))
    return f'<nav class="crumbs wrap" aria-label="Breadcrumb"><ol>{lis}</ol></nav>'


def footer(p):
    return f"""<footer><div class="wrap">
  <div class="cols">
    <div><a class="brand" href="/"><img src="/assets/icon.svg" width="24" height="24" alt="">{C.SITE_NAME}</a>
      <p style="margin-top:10px">One drone or phone video in, a walkable, measurable 3D world out. Free and open source.</p></div>
    <div><h2>Learn</h2><ul><li><a href="/how-it-works/">How it works</a></li><li><a href="/results/">Measured results</a></li>
      <li><a href="/real-or-rendered/">Real or rendered?</a></li><li><a href="/capture-guide/">Capture guide</a></li><li><a href="/faq/">FAQ</a></li></ul></div>
    <div><h2>Use</h2><ul><li><a href="/install/">Install</a></li><li><a href="/ground-control-station/">Ground Control Station</a></li>
      <li><a href="/applications/">Applications</a></li><li><a href="/survey/">Survey lane</a></li></ul></div>
    <div><h2>Project</h2><ul><li><a href="/demo/">Demo film</a></li><li><a href="{C.REPO}">GitHub</a></li>
      <li><a href="{C.YT_URL}">YouTube</a></li><li><a href="/about/">About</a></li></ul></div>
  </div>
  <div class="legal"><span>© 2026 <a href="/about/">Kris Garg</a> · <a href="{C.REPO}/blob/main/LICENSE">MIT License</a></span>
    <span>Updated <time datetime="{p['updated']}">{p['updated']}</time></span></div>
</div></footer>"""


def render(p, css_v, js_v):
    u = url(p["path"]) if p["path"] != "/404.html" else BASE + "/"
    card = url(f"/assets/cards/{p['card']}.jpg")
    title = full_title(p["title"])
    is_demo = p["path"] == "/demo/"
    og_type = "video.other" if is_demo else "website"
    video_meta = ""
    if is_demo:
        video_meta = (f'<meta property="og:video" content="{url(C.VIDEO_FILE)}">\n<meta property="og:video:type" content="video/mp4">\n'
                      f'<meta property="og:video:width" content="1280">\n<meta property="og:video:height" content="720">\n')
    robots = "noindex, follow" if p.get("noindex") else "index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1"
    canonical = "" if p.get("noindex") else f'<link rel="canonical" href="{u}">\n'
    ld = "" if p.get("noindex") else f'<script type="application/ld+json">{json.dumps(graph(p), ensure_ascii=False, separators=(",", ":"))}</script>\n'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(p['desc'])}">
{canonical}<meta name="robots" content="{robots}">
<meta name="author" content="Kris Garg">
<meta name="theme-color" content="#0b0c10">
<meta name="color-scheme" content="dark">
<meta name="application-name" content="{C.SITE_NAME}">
<meta name="apple-mobile-web-app-title" content="{C.SITE_NAME}">
<link rel="icon" href="/favicon.ico" sizes="48x48">
<link rel="icon" href="/assets/icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/assets/icon-180.png">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="alternate" type="text/plain" href="/llms.txt" title="llms.txt">
<link rel="preload" href="/assets/fonts/Geist-Variable.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="/assets/style.css?v={css_v}">
<meta property="og:type" content="{og_type}">
<meta property="og:site_name" content="{C.SITE_NAME}">
<meta property="og:locale" content="en_US">
<meta property="og:title" content="{esc(p['title'])}">
<meta property="og:description" content="{esc(p['desc'])}">
<meta property="og:url" content="{u}">
<meta property="og:image" content="{card}">
<meta property="og:image:type" content="image/jpeg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{esc(p['card_title'])}">
{video_meta}<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{esc(p['title'])}">
<meta name="twitter:description" content="{esc(p['desc'])}">
<meta name="twitter:image" content="{card}">
<meta name="twitter:image:alt" content="{esc(p['card_title'])}">
{ld}</head>
<body>
{header(p['path'])}
{crumbs(p)}
<main id="main">
{p['body'].strip()}
</main>
{footer(p)}
<script src="/assets/site.js?v={js_v}" defer></script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Text files
# ---------------------------------------------------------------------------
def text_of(body):
    s = re.sub(r"(?is)<(script|style|svg).*?</\1>", "", body)
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = re.sub(r"(?i)</(p|h[1-6]|li|tr|div|section|pre|figure|figcaption|details|summary)>", "\n", s)
    s = re.sub(r"(?i)<(td|th)[^>]*>", " | ", s)
    s = re.sub(r"(?i)<h([1-6])[^>]*>", lambda m: "\n" + "#" * int(m.group(1)) + " ", s)
    s = re.sub(r"(?i)<li[^>]*>", "- ", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.splitlines()]
    out, blank = [], False
    for ln in lines:
        if not ln:
            if not blank:
                out.append("")
            blank = True
            continue
        out.append(ln)
        blank = False
    return "\n".join(out).strip()


def llms(pages):
    by = {p["path"]: p for p in pages}
    def line(path):
        p = by[path]
        return f"- [{p['title']}]({url(path)}): {p['desc']}"
    apps = "\n".join(line(f"/applications/{a['slug']}/") for a in C.APPS)
    return f"""# {C.SITE_NAME}

> {DESCRIPTION}

Free, MIT-licensed, by Kris Garg. Windows 10/11 with an NVIDIA GPU (CUDA 12.4); developed and measured on an RTX 3050 6 GB laptop. Source: {C.REPO}. Demo film: {C.YT_URL}. Every benchmark on the site is read from a run's own logs; survey-lane accuracy against checkpoints has not been measured yet. Last updated {max(p['updated'] for p in pages)}.

## Start here

{line('/')}
{line('/demo/')}
{line('/how-it-works/')}
{line('/results/')}
{line('/install/')}

## Using the scan

{line('/ground-control-station/')}
{line('/applications/')}
{apps}
{line('/survey/')}

## Guides

{line('/capture-guide/')}
{line('/real-or-rendered/')}
{line('/faq/')}
{line('/about/')}

## Optional

- [Full text of every page]({url('/llms-full.txt')})
- [README on GitHub]({C.REPO}#readme)
- [Gaps and limitations, line by line]({C.REPO}/blob/main/docs/GAPS_AND_OPTIMIZATIONS.md)
"""


def llms_full(pages):
    parts = [f"# {C.SITE_NAME}: every page as plain text\n\nSource: {BASE}/ · Code: {C.REPO}\n"]
    for p in pages:
        parts.append(f"\n\n---\n\nURL: {url(p['path'])}\nTitle: {p['title']}\nDescription: {p['desc']}\nUpdated: {p['updated']}\n\n{text_of(p['body'])}")
    return "".join(parts) + "\n"


def sitemap(pages):
    rows = []
    for p in pages:
        imgs = []
        for m in re.finditer(r'<img src="(/assets/img/[^"]+)"', p["body"]):
            if m.group(1) not in imgs:
                imgs.append(m.group(1))
        img_xml = "".join(f"\n    <image:image><image:loc>{url(i)}</image:loc></image:image>" for i in imgs)
        vid_xml = ""
        if p["path"] == "/demo/":
            v = video_node()
            vid_xml = f"""
    <video:video>
      <video:thumbnail_loc>{v['thumbnailUrl'][0]}</video:thumbnail_loc>
      <video:title>{esc(v['name'])}</video:title>
      <video:description>{esc(v['description'])}</video:description>
      <video:content_loc>{v['contentUrl']}</video:content_loc>
      <video:player_loc>{v['embedUrl']}</video:player_loc>
      <video:duration>{C.VIDEO_SECONDS}</video:duration>
      <video:publication_date>{C.VIDEO_UPLOADED}</video:publication_date>
      <video:family_friendly>yes</video:family_friendly>
    </video:video>"""
        rows.append(f"  <url>\n    <loc>{url(p['path'])}</loc>\n    <lastmod>{p['updated']}</lastmod>{img_xml}{vid_xml}\n  </url>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
            'xmlns:image="http://www.google.com/schemas/sitemap-image/1.1" '
            'xmlns:video="http://www.google.com/schemas/sitemap-video/1.1">\n' + "\n".join(rows) + "\n</urlset>\n")


ROBOTS = f"""# {BASE}
# Everything here is public and meant to be found, by search engines and AI assistants alike.
User-agent: *
Allow: /

Sitemap: {BASE}/sitemap.xml
"""

MANIFEST = {
    "name": f"{C.SITE_NAME}: drone and phone video to walkable 3D world", "short_name": C.SITE_NAME,
    "description": DESCRIPTION, "start_url": "/", "scope": "/", "display": "browser", "lang": "en",
    "background_color": "#0b0c10", "theme_color": "#0b0c10",
    "icons": [{"src": "/assets/icon-192.png", "sizes": "192x192", "type": "image/png"},
              {"src": "/assets/icon-512.png", "sizes": "512x512", "type": "image/png"},
              {"src": "/assets/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
              {"src": "/assets/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
}

# Search engine verification. The Google file and the Bing file are the account-level
# tokens already used for stickersearch.krisgarg.in; if a console offers a different
# one for this property, replace it here.
VERIFY = {
    "googled5d37e0bdf84eec1.html": "google-site-verification: googled5d37e0bdf84eec1.html",
    "BingSiteAuth.xml": '<?xml version="1.0"?>\n<users>\n\t<user>D54727EB21B3798EB16529E80094C7C3</user>\n</users>\n',
    # Yandex issues one file per site (webmaster.yandex.com, site https://videoto3d.krisgarg.in).
    "yandex_9f127b73ab57e63e.html": ('<html>\n<head>\n<meta http-equiv="Content-Type" content="text/html; charset=UTF-8">\n'
                                     '</head>\n<body>Verification: 9f127b73ab57e63e</body>\n</html>\n'),
}


def build(out):
    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True)
    # static assets
    for item in STATIC.iterdir():
        if item.name == "favicon.ico":
            shutil.copy2(item, out / "favicon.ico")
        elif item.is_dir():
            shutil.copytree(item, out / "assets" / item.name)
        else:
            shutil.copy2(item, out / "assets" / item.name)
    missing = [k for k in C.IMAGES if not (STATIC / "img" / (C.IMAGES[k][1] + ".jpg")).exists()]
    if missing:
        sys.exit(f"missing pictures for {missing}: run website/make_assets.py first")
    # the film
    film = ROOT / "docs" / "media" / "demo.mp4"
    (out / "media").mkdir()
    shutil.copy2(film, out / C.VIDEO_FILE.lstrip("/"))

    css_v, js_v = h(STATIC / "style.css"), h(STATIC / "site.js")
    pages = C.pages()
    for p in pages:
        if not (STATIC / "cards" / f"{p['card']}.jpg").exists():
            sys.exit(f"missing share card {p['card']}.jpg: run website/make_assets.py")
        dest = out / p["path"].lstrip("/") / "index.html"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(render(p, css_v, js_v), encoding="utf-8")
    nf = dict(path="/404.html", title="Page not found", desc="This page is not here. Try the demo, the install guide or the FAQ.",
              body=C.not_found(), kind="WebPage", image="poster", card="home", card_title=C.SITE_NAME, crumbs=[],
              updated=C.LAUNCH, noindex=True)
    (out / "404.html").write_text(render(nf, css_v, js_v), encoding="utf-8")

    (out / "robots.txt").write_text(ROBOTS, encoding="utf-8")
    (out / "sitemap.xml").write_text(sitemap(pages), encoding="utf-8")
    (out / "llms.txt").write_text(llms(pages), encoding="utf-8")
    (out / "llms-full.txt").write_text(llms_full(pages), encoding="utf-8")
    (out / "manifest.webmanifest").write_text(json.dumps(MANIFEST, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / f"{INDEXNOW_KEY}.txt").write_text(INDEXNOW_KEY, encoding="utf-8")
    for name, body in VERIFY.items():
        (out / name).write_text(body, encoding="utf-8")
    (out / "CNAME").write_text(BASE.split("//")[1] + "\n", encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    (out / "indexnow-urls.txt").write_text("\n".join(url(p["path"]) for p in pages) + "\n", encoding="utf-8")
    return pages


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "_site"))
    a = ap.parse_args()
    built = build(Path(a.out))
    print(f"built {len(built)} pages + 404 into {a.out}")
