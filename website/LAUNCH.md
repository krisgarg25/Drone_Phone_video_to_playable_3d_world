# Launch checklist: videoto3d.krisgarg.in

## Status on 2026-12-13

| Step | State |
|---|---|
| Cloudflare CNAME `videoto3d` → `krisgarg25.github.io`, DNS only | Done |
| GitHub Pages: custom domain, certificate approved, HTTPS enforced | Done |
| GitHub: description, homepage, 20 topics, social preview | Done |
| Google Search Console (krisgarg25@gmail.com): URL-prefix property verified (HTML file), sitemap submitted, indexing requested for `/`, `/demo/`, `/real-or-rendered/`, `/how-it-works/`, `/install/` | Done |
| Rich Results Test on `/demo/`: Videos, Breadcrumbs, Image Metadata all valid | Done |
| Bing Webmaster Tools (krisgarg25@gmail.com): verified (XML file), sitemap submitted | Done |
| Yandex Webmaster (krisgarg25@gmail.com): verified (HTML file), all 20 pages sent to Reindex. Its sitemap tool is read-only for now; `robots.txt` declares the sitemap, as Yandex asks | Done |
| IndexNow (indexnow.org, Bing, Yandex): all 20 URLs accepted; the workflow pings again on every deploy | Done |
| Brave Search: `/`, `/demo/`, `/real-or-rendered/`, `/how-it-works/` submitted | Done |
| YouTube description, chapters, tags, category (section 7) | Yours to paste |
| Links from elsewhere (section 8) | Yours to post |

The sections below are the reference for each step, for re-doing or for the next site.

## 1. DNS, in Cloudflare (2 minutes)

Add one record to `krisgarg.in`. Leave `stickersearch` and every other record alone.

| Type | Name | Target | Proxy status | TTL |
|---|---|---|---|---|
| CNAME | `videoto3d` | `krisgarg25.github.io` | **DNS only** (grey cloud) | Auto |

DNS only matters: GitHub issues the HTTPS certificate itself and cannot while Cloudflare proxies
the name. This is the same set-up `stickersearch` uses, and `krisgarg.in` is already a verified
GitHub Pages domain on your account, so nobody else can claim the new subdomain.

Within about 15 minutes **GitHub → repository → Settings → Pages** shows the DNS check passing,
then a certificate. Tick **Enforce HTTPS** once it is offered.

Why this does not touch Sticker Search: each hostname is its own site to Google and Bing, with its
own favicon, site name, sitemap and Search Console property. This site has its own logo (the
amber-topped cube), its own `WebSite` name ("Video to 3D") and links to Sticker Search only once,
from its About page.

## 1b. GitHub social preview (30 seconds, no API exists for it)

**Settings → General → Social preview → Edit → Upload an image** →
`docs/media/social-preview.png`. Links to the repository on X, LinkedIn, Slack and Discord then
show the drone frame beside its render instead of GitHub's generic card.

Already done through the API: Pages is on (source: GitHub Actions) with the custom domain set,
the description and homepage point at the site, and the repository has 20 topics.

## 2. Google Search Console

Best: one **Domain property** for `krisgarg.in` (Add property → Domain → `krisgarg.in` → Google
offers to add the TXT record in Cloudflare for you). It covers `stickersearch`, `videoto3d` and
anything you add later, and each one can still be filtered on its own.

Or a **URL-prefix property** for `https://videoto3d.krisgarg.in/` with the **HTML file** method:
`googled5d37e0bdf84eec1.html` (your account's file, as used for Sticker Search) is already
published at the site root. If Search Console offers a different file name, add it to `VERIFY`
in `website/build.py` and push.

Then:
1. **Sitemaps** → submit `https://videoto3d.krisgarg.in/sitemap.xml`.
2. **URL inspection** → Request indexing for `/`, `/demo/`, `/real-or-rendered/`,
   `/how-it-works/` and `/install/`.
3. **Settings → Generative AI features**: leave them on, so pages can appear in AI Overviews and
   AI Mode.
4. Check the markup: <https://search.google.com/test/rich-results?url=https://videoto3d.krisgarg.in/demo/>

## 3. Bing Webmaster Tools (also feeds DuckDuckGo, Yahoo and Ecosia)

**Add site → Import from Google Search Console** is fastest. Or add
`https://videoto3d.krisgarg.in/` with the **XML file** method: `BingSiteAuth.xml` with your
account's code is already published. Submit the sitemap. IndexNow pings go out automatically after
every deploy (see the `indexnow` job in `.github/workflows/pages.yml`).

## 4. Yandex Webmaster

<https://webmaster.yandex.com> → Add site → `https://videoto3d.krisgarg.in/` → choose **HTML file**.
Yandex gives a per-site file; this site's, `yandex_9f127b73ab57e63e.html`, is already in `VERIFY`
in `website/build.py`. If Yandex ever issues a new one, replace it there, push, and press Verify. Then **Indexing → Sitemap
files** → add the sitemap. IndexNow already covers Yandex.

## 5. Brave Search

Brave has no webmaster console. Submit at <https://search.brave.com/submit-url>: the home page,
`/demo/` and `/real-or-rendered/`. No account needed; it crawls what Googlebot can.

## 6. Naver, Seznam and others

Covered by IndexNow automatically. Nothing to do.

## 7. YouTube (the film has no description, tags or chapters yet)

Video: <https://www.youtube.com/watch?v=3zk7qT2mFZs> → Edit in YouTube Studio.

- **Category:** Science & Technology (it is "People & Blogs" now).
- **Title** (optional, keeps the hook and adds the search term):
  `Real or Rendered? A 3D World from One Drone Video (Gaussian Splatting)`
- **Tags:** drone video to 3d model, gaussian splatting, 3d gaussian splatting, photogrammetry,
  colmap, gsplat, drone mapping, digital twin, 3d reconstruction, video to 3d, walkable 3d world,
  open source
- **Pinned comment:** `Website, chapters and the real-or-rendered test: https://videoto3d.krisgarg.in/`
- **Description** (chapters start at 0:00 and are at least 10 s apart, so YouTube will show them):

```text
One of these frames is from a drone video. The other was rendered from a 3D model built from it. Which one is real?

This free, open-source pipeline turns one 12-second drone clip into a 3D world you can explore, measure, inspect, flood, plan on and walk through, using COLMAP structure-from-motion and 3D Gaussian Splatting (gsplat) on a 6 GB laptop GPU.

▶ Website, chapters and the ten-pair "real or rendered?" test: https://videoto3d.krisgarg.in/
💻 Code (MIT): https://github.com/krisgarg25/Drone_Phone_video_to_playable_3d_world
📏 Measured results, from the run logs: https://videoto3d.krisgarg.in/results/
🛠 Install guide: https://videoto3d.krisgarg.in/install/
🎥 How to film for 3D reconstruction: https://videoto3d.krisgarg.in/capture-guide/

Chapters
0:00 Real or rendered?
0:18 Explore: flight path, collision mesh, photos
0:42 Measure
1:07 Inspect
1:34 Operations
2:09 Mission
2:47 Plan
3:23 Place
3:33 How it's made
4:01 Keyframes and camera solve
4:17 Training, collision surface and the final check

In the Ground Control Station: explore, measure, inspect, operations, digital twin, plan, mission, place and walk.
Application profiles: reconnaissance, urban planning, disaster assessment, construction, border mapping, infrastructure inspection, archaeology and digital twins.
Survey deliverables: LAS, GeoTIFF, OBJ, PLY, glTF and FBX.

Built on COLMAP, gsplat, PlayCanvas and splat-transform.

#GaussianSplatting #Photogrammetry #DroneMapping
```

## 8. Links from elsewhere (what moves rankings most)

A new hostname ranks on the links pointing at it. Places where this project genuinely belongs:

- A pull request to <https://github.com/MrNeRF/awesome-3D-gaussian-splatting> (tools / applications).
- r/GaussianSplatting, r/photogrammetry and r/drones: a post with the real-or-rendered test.
- Hacker News: "Show HN: Drone video to a walkable 3D world on a 6 GB GPU".
- Your GitHub profile README and LinkedIn: link `https://videoto3d.krisgarg.in/`.

## After launch

- Search Console → Pages: everything in the sitemap should be indexed within a few weeks.
- Search Console → Performance → filter by page; Video pages report for `/demo/`.
- Re-run `website/make_assets.py` and push after changing any title, picture or card.
