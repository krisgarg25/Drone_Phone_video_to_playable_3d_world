"""Every page of videoto3d.krisgarg.in, as data.

Rules for this file, the same as for the README:
- Quote only numbers the README quotes from a run's own logs (work/<scene>/...), with
  the caveat that goes with them. A missing number is better than a wrong one.
- Describe a tool the way the app does: the one-line `what` text of each task in
  groundcontrol/components/*-panel.tsx.
- Planned is not shipped. Survey-lane accuracy is unmeasured and every page that
  touches it says so.
"""
from html import escape as esc

BASE = "https://videoto3d.krisgarg.in"
REPO = "https://github.com/krisgarg25/Drone_Phone_video_to_playable_3d_world"
YT_ID = "3zk7qT2mFZs"
YT_URL = f"https://www.youtube.com/watch?v={YT_ID}"
YT_CHANNEL = "https://www.youtube.com/@KrisGarg-x7l"
GITHUB_USER = "https://github.com/krisgarg25"
SITE_NAME = "Video to 3D"
LAUNCH = "2026-12-13"
VIDEO_FILE = "/media/real-or-rendered-3d-world-from-one-drone-video.mp4"
VIDEO_TITLE = "Real or Rendered? A 3D World Built from One Drone Video"
VIDEO_UPLOADED = "2026-10-12T22:51:21-07:00"
VIDEO_SECONDS = 280

# ---------------------------------------------------------------------------
# Images. make_assets.py writes <slug>-<w>.webp for each width and <slug>.jpg;
# dimensions are the source's and are checked there.
# ---------------------------------------------------------------------------
IMAGES = {
    "explore":    ("docs/media/film/explore.jpg", "explore-drone-flight-path-on-gaussian-splat", 1280, 720),
    "measure":    ("docs/media/film/measure.jpg", "measure-boulder-height-on-3d-scan", 1280, 720),
    "inspect":    ("docs/media/film/inspect.jpg", "inspect-every-photo-that-saw-a-point", 1280, 720),
    "heritage":   ("docs/media/film/heritage.jpg", "local-relief-map-draped-on-3d-scan", 1280, 720),
    "operations": ("docs/media/film/operations.jpg", "drivable-access-route-on-scanned-terrain", 1280, 720),
    "mission":    ("docs/media/film/mission.jpg", "route-exposure-on-3d-terrain", 1280, 720),
    "plan":       ("docs/media/film/plan.jpg", "proposed-building-swipe-on-3d-scan", 1280, 720),
    "walk":       ("docs/media/film/walk.jpg", "first-person-walk-in-drone-reconstruction", 1280, 720),
    "poster":     ("docs/media/demo-poster.jpg", "real-or-rendered-drone-frame-vs-3d-render", 1280, 720),
    "viewer":     ("docs/images/walk-rocks.jpg", "third-person-walk-on-gaussian-splat-viewer", 1280, 720),
    "collider":   ("docs/images/ground-walk-hud.jpg", "collision-mesh-wireframe-under-walker", 1902, 970),
    "quiz-a":     ("video_production/film/assets/quiz/render.png", "frame-41-a", 1280, 720),
    "quiz-b":     ("video_production/film/assets/quiz/real.png", "frame-41-b", 1280, 720),
    "ab-labeled": ("results/side_by_side/rocks_AB_02_labeled.jpg", "real-drone-frame-above-gaussian-splat-render-below", 900, 1018),
}
for _i in range(10):
    IMAGES[f"ab{_i}"] = (f"results/blinded/rocks_AB_{_i:02d}.jpg", f"real-or-rendered-pair-{_i + 1:02d}", 900, 1018)


def widths(key):
    w = min(IMAGES[key][2], 1280)
    return [w // 2, w]


def src(key, width=None):
    """URL of one variant; the largest when width is None, the JPEG when width == 'jpg'."""
    slug = IMAGES[key][1]
    if width == "jpg":
        return f"/assets/img/{slug}.jpg"
    return f"/assets/img/{slug}-{width or widths(key)[-1]}.webp"


def dims(key):
    _, _, w, h = IMAGES[key]
    big = widths(key)[-1]
    return big, round(h * big / w)


def img(key, alt, sizes="(max-width: 900px) 100vw, 560px", eager=False, cls=""):
    ws = widths(key)
    w, h = dims(key)
    srcset = ", ".join(f"{src(key, x)} {x}w" for x in ws)
    load = 'fetchpriority="high"' if eager else 'loading="lazy"'
    c = f' class="{cls}"' if cls else ""
    return (f'<img src="{src(key)}" srcset="{srcset}" sizes="{sizes}" width="{w}" height="{h}" '
            f'alt="{esc(alt)}" {load} decoding="async"{c}>')


def shot(key, alt, caption, href=None, sizes="(max-width: 620px) 100vw, (max-width: 900px) 50vw, 380px"):
    inner = img(key, alt, sizes) + f"<figcaption>{caption}</figcaption>"
    if href:
        return f'<a class="shot" href="{href}"><figure style="margin:0">{inner}</figure></a>'
    return f'<figure class="shot">{inner}</figure>'


def table(head, rows, num_cols=()):
    th = "".join(f"<th scope=\"col\">{h}</th>" for h in head)
    body = []
    for r in rows:
        cells = "".join(f'<td class="num">{c}</td>' if i in num_cols else f"<td>{c}</td>" for i, c in enumerate(r))
        body.append(f"<tr>{cells}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def code(text, lang=""):
    return f"<pre><code>{esc(text.strip())}</code></pre>"


def tasks(items):
    return '<ul class="tasks">' + "".join(f"<li><b>{esc(a)}</b><span>{esc(b)}</span></li>" for a, b in items) + "</ul>"


def ticks(items):
    return '<ul class="ticks">' + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def pills(items):
    return '<ul class="pills">' + "".join(f"<li>{esc(x)}</li>" for x in items) + "</ul>"


def faq_block(qas):
    return '<div class="faq">' + "".join(
        f'<details id="{qid}"><summary>{esc(q)}</summary><div class="a">{a}</div></details>' for qid, q, a in qas) + "</div>"


def stats(items):
    return '<dl class="stats">' + "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in items) + "</dl>"


def cta(*buttons):
    return '<div class="cta">' + "".join(buttons) + "</div>"


GH_ICON = ('<svg viewBox="0 0 16 16" aria-hidden="true" fill="currentColor"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')
PLAY_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4.5v15l13-7.5z"/></svg>'


def btn(href, label, kind=""):
    cls = f"btn {kind}".strip()
    return f'<a class="{cls}" href="{href}">{label}</a>'


GITHUB_BTN = btn(REPO, GH_ICON + " Code on GitHub")
STAR_BTN = btn(REPO + "/stargazers", "★ Star the repo", "ghost")

# ---------------------------------------------------------------------------
# Shared facts (README, "Measured, not promised").
# ---------------------------------------------------------------------------
DRONE_ROWS = [
    ["Keyframes", "72 selected automatically", "<code>logs/01-keyframes.log</code>"],
    ["Camera solve (COLMAP)", "<b>72 / 72 registered</b>, first attempt", "<code>logs/02-colmap.log</code>"],
    ["Gaussian budget", "3,000,000 requested → <b>1,115,861</b> allowed by 5.0 GiB free VRAM", "<code>logs/04-train.log</code>"],
    ["Training (gsplat)", "15,000 steps in <b>13 min 38 s</b>, training PSNR 41.57 dB", "<code>logs/04-train.log</code>"],
    ["Model", "232,940 Gaussians trained, 129,211 shipped to the browser", "<code>splat.ply</code>, <code>scene.ply</code>"],
    ["World gate", "14 checks: <b>13 pass, 1 not applicable</b>, 0 hard failures", "<code>world_check.json</code>"],
    ["Whole run", "<b>18 min 16 s</b>, 17 steps", "<code>report.json</code>"],
    ["Walk test", "<b>65.4 m walked, 0 falls</b>; 12 of 71 samples airborne", "<code>walktest/walk_log.json</code>"],
]
DRONE_CAVEAT = ("<b>Caveat, stated plainly.</b> In that 18-minute run the walk-test step itself crashed on a "
                "viewer script error, so the run is recorded as <code>partial</code>. The 65.4 m walk log comes "
                "from re-running the walk test the next day against the same build.")
PHONE_ROWS = [
    ["Camera solve", "480 of 487 keyframes registered (98.6%)"],
    ["Model", "486,474 Gaussians trained, 357,247 shipped"],
    ["World gate", "13 pass, 1 not applicable"],
    ["Walk test", "9.6 m walked inside the room, 0 falls, 0 of 331 samples airborne"],
]

FLOW = [
    ("Video", "One drone or phone clip, or several clips of the same place. Optional phone AR pose logs."),
    ("Keyframes", "Sharpness- and overlap-filtered frames, sized to the GPU."),
    ("COLMAP structure-from-motion", "Camera poses and sparse tie points, with a ladder of rescue strategies when the first try fails."),
    ("gsplat training", "3D Gaussian Splatting on CUDA, with a budget sized from the VRAM free at that moment."),
    ("World frame", "Gravity direction and metric scale from a physical ruler."),
    ("Collider", "A voxel collision shell and two candidate ground surfaces."),
    ("World gate", "14 checks: is it the right way up, and can you stand on it?"),
    ("Walk test", "A headless autopilot walks the world and logs ground contact every half second."),
    ("Browser viewer", "PlayCanvas: third-person walk, drone flight, first person, VR."),
]

STEPS26 = [
    ("keyframes", "Extract sharpness-filtered keyframes from one or more clips."),
    ("frames", "<i>Conditional.</i> Flatten illumination in a copy used only for matching."),
    ("priors", "<i>Conditional.</i> Turn a phone AR pose log into COLMAP pose priors."),
    ("colmap", "Plan-driven structure-from-motion with a ladder of rescue strategies."),
    ("poses", "Parse the COLMAP model into per-keyframe poses."),
    ("dynamics", "Mask moving objects; keep the result only if more frames register."),
    ("train", "3D Gaussian Splatting training (gsplat, CUDA)."),
    ("frame", "Solve the world frame: gravity direction and metric scale."),
    ("depth", "<i>Advisory.</i> Monocular metric depth as an independent second ruler."),
    ("export", "Write viewer assets in final coordinates."),
    ("sky", "<i>Conditional.</i> Cull sky fill on outdoor scenes."),
    ("clouds", "<i>Conditional.</i> Cull cloud fill on outdoor scenes."),
    ("reexport", "<i>Conditional.</i> Re-export after the cull."),
    ("colors", "Colour the ground from the splat."),
    ("collider", "Voxel collision mesh via <code>@playcanvas/splat-transform</code>."),
    ("objects", "Box colliders for things standing on the floor."),
    ("surface", "Build both candidate grounds and ship the one that walks better."),
    ("nav", "<i>Advisory.</i> Bake a navigation mesh."),
    ("semantics", "<i>Advisory.</i> Label ground, road, building, vegetation, obstacle."),
    ("rooms", "<i>Advisory.</i> Detect floor, ceiling and walls in interiors."),
    ("texture", "<i>Advisory.</i> Bake the video frames into a UV texture."),
    ("gate", "The world gate: is it the right way up, and can you stand on it?"),
    ("audit", "<i>Advisory.</i> Compare the finished world with the preset it was built as."),
    ("evals", "<i>Advisory.</i> Render the splat offline at evaluation poses."),
    ("pairs", "<i>Advisory.</i> Compose blinded real-vs-render A/B stacks."),
    ("walktest", "Drive the viewer headlessly and log the walk."),
]

# Chapters of the 4:40 film (renders/Final Render - short.mp4, the cut on YouTube),
# read off the film's own chapter slates.
CHAPTERS = [
    (0, "Real or rendered?", "Two frames side by side: one is frame 41 of the drone video, the other was rendered from the 3D model built from that video. A countdown, then the answer."),
    (18, "Explore", "One 12-second drone flight became 72 photos and one 3D model, and everything after this runs on it. The drone's flight path as solved, the collision mesh under the picture, and a click on any photo to fly to where it was taken. Also shown: feature points, camera coverage and object types."),
    (42, "Measure", "The height of a boulder from two clicks, foot then top, named and saved. Also shown: distance, area, volume of a pile above the ground, and notes pinned to the model."),
    (67, "Inspect", "Click a spot on the boulder and every source photo that saw it appears; view the spot from the original photo and save it to the defect list. The heritage tools drape a local relief map over the site, cut a true-scale section and write an archive record of how the model was made."),
    (94, "Operations", "Raise water from one point and watch the valley fill along the terrain; draw a fence line, place an observation post and see what it can see. Also shown: a route a vehicle can still drive, map tiles, a relief camp layout and crane clearances for site logistics."),
    (129, "Mission", "Mark the objective, draw the route in, and see how much of it an enemy post can see. Terrain shows where vehicles can move. Also shown: a night rehearsal in first person, a sand-table brief and landing zones for a helicopter."),
    (167, "Plan", "On generated open ground: a proposed building, its floors, a road past it, and a swipe between the site as it is and as proposed. Planning rules flag anything a scheme breaks."),
    (203, "Place", "Real-size furniture, or your own 3D models, dropped onto the scanned ground and checked for standing on it."),
    (213, "How it's made", "One pass of drone video, 12 seconds at 1280×720, no ground markers. Drop the video in, press Reconstruct; the pipeline watches the footage and picks its own steps."),
    (241, "Keyframes and camera solve", "The sharpest frames are kept. The same points are found across many photos, and COLMAP places every camera in 3D."),
    (257, "Training, collision surface and the final check", "The model learns to look like the photos on the GPU, a solid surface is built under the picture, and the render is compared against the real frame 41 with a wipe."),
]


def ts(sec):
    return f"{sec // 60}:{sec % 60:02d}"


# ---------------------------------------------------------------------------
# Ground Control modes and tasks (groundcontrol/components/*-panel.tsx).
# ---------------------------------------------------------------------------
MODES = [
    ("explore", "Explore", "explore",
     "Inspect the splat, point cloud, mesh, orthomosaic and elevation layers.",
     [("Flight path", "The drone's camera path as COLMAP solved it, drawn over the model."),
      ("Collision mesh", "The solid surface under the picture, the one you walk and measure on."),
      ("Photo strip", "Click a photo to fly to where it was taken and see the spot up close."),
      ("Feature points", "The sparse tie points the camera solve was built from."),
      ("Camera coverage", "Where the cameras looked, and where nothing did."),
      ("Object types", "Buildings, trees and plants, and obstacles found in the scan.")]),
    ("measure", "Measure", "measure",
     "Distance, area, stockpile volume, cut and fill, cross-sections. Every readout says whether it is in real-world metres, approximate metres or has no real scale.",
     [("Distance", "Straight line or a path."),
      ("Height", "Click the foot, then the top."),
      ("Area", "Trace around a shape."),
      ("Volume", "A pile above the ground."),
      ("Note", "Mark something you saw.")]),
    ("inspect", "Inspect", "inspect",
     "Crack candidates, tilt, wire sag, cloud-to-cloud change. Click a defect to see every source frame that saw it.",
     [("Log a defect", "Click damage on the model, check the photos that saw it, then save it to the list."),
      ("Defect list", "Everything logged so far. Open one to change its status or look for cracks."),
      ("Pole tilt", "Click the foot of a pole, mast or tower to see how far it leans."),
      ("Cable sag", "Click both ends of a cable to measure how much it sags and how high it clears the ground."),
      ("What moved", "Compare with an older scan of the same site to find surfaces that moved."),
      ("Relief maps", "Shaded maps that bring out faint banks, ditches and wall lines."),
      ("Cut a section", "Click two points to draw a true-scale profile through the site."),
      ("Archive record", "A record of how the model was made, with a checksum for every file."),
      ("Restoration idea", "Sketch a missing wall or tower, clearly marked as a guess.")]),
    ("operations", "Operations", "operations",
     "First map during the flight, change detection, damage grading, debris volume, flood and access routing, construction quantities and border coverage.",
     [("First map", "The quick map made while the drone was still flying."),
      ("What changed", "Compare with the flight before the event: what got higher and what got lower."),
      ("Building damage", "Grade every building as intact, partly damaged or collapsed."),
      ("Debris volume", "Outline a debris pile or landslide to get its volume."),
      ("People & vehicles", "Put the people and vehicles seen in the video onto the map."),
      ("Road access", "Find blocked roads and a route a vehicle can still drive."),
      ("Flood", "Raise the water from one point and see what goes under."),
      ("Relief camp", "Lay out tents, helipads and staging areas on the scan."),
      ("Stockpile volume", "Outline a stockpile to get its volume against the earlier flight."),
      ("Cut & fill", "How much earth is still to dig or fill to reach the design."),
      ("Built vs design", "Compare what was built with the BIM or CAD model."),
      ("Site logistics", "Place cranes, offices and yards and check crane clearances."),
      ("Line coverage", "Which stretches of a border or fence your observation posts can see."),
      ("Map tiles", "Cut the site into height-map and point-cloud tiles for GIS.")]),
    ("twin", "Twin", None,
     "Compare epochs, keep an inventory, export CityJSON and 3D Tiles.",
     [("As it looks", "The photo-real model. Good for seeing, not for measuring."),
      ("As measured", "The solid surface every distance, height and volume is taken on."),
      ("How sure", "Where the drone saw the surface well, and where it did not."),
      ("Assets", "Every building, tree and pole found in the scan, with its measurements and your own details."),
      ("Versions", "Each flight of this site is a version. Nothing is overwritten."),
      ("Game engine", "Package the model for Unity, Unreal or Cesium.")]),
    ("plan", "Plan", "plan",
     "Draw a proposal on the scan, check setback rules, run a shadow study.",
     [("Draw", "Pick what to add, then click on the ground in the 3D view."),
      ("Shapes", "Everything in this scheme. Click one here or on the model to edit it."),
      ("Rules", "Plots carry planning rules; anything that breaks one is listed here."),
      ("Impact", "What the scheme changes compared with the site as scanned."),
      ("Existing", "Buildings already on the site: mark any for demolition, or check how much of their walls the drone saw."),
      ("Sunlight", "Shadows at one moment, or hours of sun lost over a day."),
      ("Share", "Export the scheme for GIS or CAD, or bring in land parcels.")]),
    ("mission", "Mission", "mission",
     "MGRS coordinates, line of sight, viewsheds, route exposure, landing-zone checks, rehearsal with an after-action review.",
     [("Mark", "Put enemy posts, the objective, routes and phase lines on the ground."),
      ("Plan items", "Everything marked so far. Click one here or on the model to change it."),
      ("Exposure", "How long each route is seen by the enemy, and where the hidden ground is."),
      ("Landing zones", "Find flat, clear circles big enough for a helicopter."),
      ("Enemy guess", "Where an enemy would most likely watch your route from, and people or vehicles seen in the video."),
      ("Terrain", "Where vehicles and people can move, and tall obstacles."),
      ("Rehearse", "Walk the mission in first person against the planned enemy, then review the run."),
      ("Brief", "A sand-table view for the briefing, a live exercise, and a pack for GPS devices.")]),
    ("place", "Place", None,
     "Stage furniture and equipment on the scanned floor.",
     [("Furniture library", "Pick an item, then click the floor; each piece reports whether it stands on the scanned floor."),
      ("Import glTF model", "Bring your own 3D model into the scene at real size."),
      ("Move and raise", "Nudge, raise, lower or delete the selected piece.")]),
    ("walk", "Walk", "walk",
     "Third-person walk over the verified collision surface.",
     [("Walk", "WASD to walk, Shift to run, on the surface the world gate passed."),
      ("First person", "Switch views and look around at human scale."),
      ("Snapshot", "Save a picture of any view with the camera button.")]),
]

# ---------------------------------------------------------------------------
# Application profiles (scripts/applications.py).
# ---------------------------------------------------------------------------
FORMAT_NAMES = {"las": "LAS point cloud", "geotiff": "GeoTIFF orthomosaic and elevation", "ply": "PLY",
                "obj": "OBJ mesh", "glb/gltf": "glTF / GLB", "fbx": "FBX"}
TAB_NAMES = {"layers": "Explore", "measure": "Measure", "mission": "Mission", "ops": "Operations", "walk": "Walk",
             "plan": "Plan", "twin": "Twin", "inspect": "Inspect", "place": "Place"}

APPS = [
    dict(id="military", slug="military-reconnaissance", short="Military reconnaissance",
         name="Military reconnaissance and mission planning", img="mission",
         title="Drone Video to 3D Terrain for Reconnaissance & Mission Planning",
         desc="Turn one pass of drone video into 3D terrain for MGRS coordinates, line of sight, viewsheds, route exposure, landing zones and a first-person rehearsal.",
         lead="One pass over an objective, a laptop with no network, and hours rather than days to plan. The scan becomes ground the team can measure, see across and walk before anyone goes there.",
         who="Section and platoon commanders, intelligence cells, planners and instructors.",
         questions=["Where is that, in MGRS, and how high is it?", "What can be seen from this point, and what cannot?",
                    "How long is each route seen by the enemy, and where is the dead ground?",
                    "Where can a helicopter land?", "Can we rehearse the route before we walk it?"],
         tools=[m for m in MODES if m[0] == "mission"][0][4],
         presets=["corridor", "drone", "drone_mapping"], products=["las", "geotiff", "glb/gltf", "ply"],
         checks=["time to first target coordinate", "CE90 against surveyed checkpoints", "a planted person detected",
                 "route exposure computed", "a rehearsal with its after-action review"],
         flight="corridor"),
    dict(id="urban", slug="urban-planning", short="Urban planning",
         name="Urban planning and smart cities", img="plan",
         title="3D Model from Drone Video for Urban Planning & Shadow Studies",
         desc="Measure building heights, draw a proposed building or road on a real drone scan, check planning rules, run a sunlight study and swipe existing against proposed.",
         lead="Planning decisions are about change that does not exist yet. Drawing it onto a measured scan of the real block lets a committee see the scheme, its rule breaches and its shadows before anything is built.",
         who="Town planners, development authorities, municipal engineers and architects presenting to committees.",
         questions=["How tall are these buildings?", "Does this proposal break a setback or height rule?",
                    "What does it shade, and for how many hours?", "What does the street look like before and after?"],
         tools=[m for m in MODES if m[0] == "plan"][0][4],
         presets=["outdoor_building", "drone"], products=["obj", "ply", "las", "geotiff", "glb/gltf", "fbx"],
         checks=["five building heights within 0.5 m", "a road impact table", "a rule violation fixed by an edit",
                 "a before/after swipe", "facade completeness per class"],
         flight="orbit"),
    dict(id="disaster", slug="disaster-assessment", short="Disaster assessment",
         name="Disaster damage assessment", img="operations",
         title="Drone Video to 3D Map for Disaster Damage Assessment",
         desc="A first map while the drone is still flying, building damage grades, debris volume, blocked roads, flood extent and relief-camp layout, from one drone video.",
         lead="Minutes matter, the network is poor and there is often no 3D data from before the event. The scan answers what changed, how much debris there is and how to get a vehicle in.",
         who="Disaster response forces, district disaster management authorities, insurers and relief NGOs.",
         questions=["What changed since the flight before the event?", "Which buildings are intact, damaged or collapsed?",
                    "How much debris is there?", "Which roads are blocked, and what route can a vehicle still drive?",
                    "Where does the water go?"],
         tools=[t for t in [m for m in MODES if m[0] == "operations"][0][4] if t[0] in
                ("First map", "What changed", "Building damage", "Debris volume", "People & vehicles", "Road access", "Flood", "Relief camp")],
         presets=["drone_mapping", "drone"], products=["geotiff", "las", "ply"],
         checks=["time to first map", "debris volume within 10% of a measured reference",
                 "people absent from the mesh and present as points"],
         flight="grid"),
    dict(id="construction", slug="construction-monitoring", short="Construction monitoring",
         name="Construction progress monitoring", img="measure",
         title="Drone Stockpile Volume, Cut & Fill and Progress from Video",
         desc="Weekly drone video into stockpile volumes, cut and fill against a design surface, change since the last flight, built-versus-design and crane clearance checks.",
         lead="The same site is flown every week, and volumes and progress matter more than photorealism. Relative accuracy between flights matters more than absolute position.",
         who="Project managers, site engineers, quantity surveyors and lenders' engineers.",
         questions=["How big is that stockpile this week?", "How much is still to cut or fill against the design?",
                    "What changed since the last flight?", "Does the structure match the BIM or CAD model?",
                    "Does the crane clear everything?"],
         tools=[t for t in [m for m in MODES if m[0] == "operations"][0][4] if t[0] in
                ("Stockpile volume", "Cut & fill", "Built vs design", "What changed", "Site logistics")]
               + [("Volume", "A pile above the ground, from the Measure tools.")],
         presets=["drone_mapping", "drone"], products=["las", "geotiff", "ply", "obj"],
         checks=["change above the level of detection found, unchanged ground clean", "a pile volume within 5%"],
         flight="grid"),
    dict(id="border", slug="border-mapping", short="Border and corridor mapping",
         name="Border and strategic area mapping", img="operations",
         title="Border & Corridor Mapping from Drone Video: Change and Blind Spots",
         desc="Long straight drone passes into tiled maps, change since the last flight, terrain profiles and which stretches of a fence each observation post can see.",
         lead="Long straight flights along a fence or a line, sometimes oblique. The questions are what changed, where exactly, and what can be seen from where.",
         who="Border guarding forces, strategic planners and infrastructure agencies near borders.",
         questions=["What changed along the line since the last pass?", "Where are the blind spots between posts?",
                    "What does the terrain profile look like along the border?", "Which tiles go to GIS?"],
         tools=[t for t in [m for m in MODES if m[0] == "operations"][0][4] if t[0] in ("Line coverage", "What changed", "Map tiles")]
               + [t for t in [m for m in MODES if m[0] == "mission"][0][4] if t[0] in ("Exposure", "Terrain")],
         presets=["corridor", "drone_mapping"], products=["geotiff", "las"],
         checks=["a corridor of 1 km or more aligned", "CE90 against surveyed checkpoints", "a planted change found",
                 "a blind-spot map from two posts"],
         flight="corridor"),
    dict(id="inspection", slug="infrastructure-inspection", short="Infrastructure inspection",
         name="Infrastructure inspection", img="inspect",
         title="Drone Inspection in 3D: Defects, Tilt, Cable Sag & Source Photos",
         desc="Click a defect on the 3D model and see every drone photo that saw it. Log defects, measure pole tilt and cable sag, and compare with an older scan.",
         lead="Close range, centimetre-level relative accuracy, and an inspector who must always get back to the photo of the defect.",
         who="Bridge, tower, power line, pipeline and dam inspectors, utilities and railways.",
         questions=["Which photos show this crack?", "Is the pylon leaning, and by how much?",
                    "How much does this cable sag, and does it clear the ground?", "What moved since the last inspection?"],
         tools=[t for t in [m for m in MODES if m[0] == "inspect"][0][4] if t[0] in
                ("Log a defect", "Defect list", "Pole tilt", "Cable sag", "What moved")],
         presets=["outdoor_building", "corridor", "drone"], products=["obj", "ply", "las", "glb/gltf"],
         checks=["five tape-measured lengths within 2%", "a defect traced back to its frames", "an inspection report generated"],
         flight="orbit"),
    dict(id="archaeology", slug="archaeology-heritage", short="Archaeology and heritage",
         name="Archaeological documentation", img="heritage",
         title="Drone Photogrammetry for Archaeology: Relief Maps & Sections",
         desc="Record a site from drone video: relief maps that reveal faint earthworks, true-scale sections, a feature register and an archive record with checksums.",
         lead="An archive-grade record with faithful texture, microtopography and sections, and no invented geometry. Anything inferred is marked as a guess.",
         who="Archaeology departments, universities and conservation architects.",
         questions=["Where are the faint banks, ditches and wall lines?", "What does a section through the site look like?",
                    "How was this model made, and can the files be trusted later?", "What changed between seasons?"],
         tools=[t for t in [m for m in MODES if m[0] == "inspect"][0][4] if t[0] in
                ("Relief maps", "Cut a section", "Archive record", "Restoration idea")]
               + [("Log a feature", "Click a feature on the model, check the photos that saw it, then save it."),
                  ("Seasonal change", "Compare with an earlier season's scan.")],
         presets=["outdoor_building", "drone"], products=["obj", "ply", "las", "geotiff", "glb/gltf", "fbx"],
         checks=["textured mesh, hillshade, a section and unobserved regions marked", "a hold-out texture check"],
         flight="orbit"),
    dict(id="twin", slug="digital-twins", short="Digital twins",
         name="Digital twin generation", img="walk",
         title="Digital Twin from Drone Video: Splat, Mesh & Engine Export",
         desc="A photo-real Gaussian splat and a measured mesh in one frame, an asset inventory, versions per flight, and packages for Unity, Unreal and Cesium.",
         lead="A living model with looks and truth: switch between the photo-real view and the measured surface, query assets, keep every flight as a version and hand the result to a game engine.",
         who="Campus, estate and facility managers, smart-city teams and simulation teams.",
         questions=["What does it look like, and what does it measure?", "Where did the drone see the surface well?",
                    "What is this building, tree or pole, and how big is it?", "Can I open it in Unity, Unreal or Cesium?"],
         tools=[m for m in MODES if m[0] == "twin"][0][4],
         presets=["outdoor_building", "drone", "drone_mapping"], products=["obj", "ply", "las", "geotiff", "glb/gltf", "fbx"],
         checks=["the splat and the mesh in one frame", "FBX, glTF and 3D Tiles open in an engine"],
         flight="orbit"),
]
APP_TABS = {
    "military": ["layers", "measure", "mission", "ops", "walk"], "urban": ["layers", "measure", "plan", "twin", "walk"],
    "disaster": ["layers", "measure", "ops", "plan"], "construction": ["layers", "measure", "ops", "plan", "twin"],
    "border": ["layers", "measure", "ops", "mission"], "inspection": ["layers", "measure", "inspect", "plan", "twin"],
    "archaeology": ["layers", "measure", "inspect", "plan", "twin", "walk"],
    "twin": ["layers", "measure", "twin", "plan", "place", "walk"],
}

FAQ = [
    ("drone-video-to-3d-model", "Can I turn a drone video into a 3D model with this?",
     "<p>Yes. Put the video in <code>videos/&lt;scene&gt;/</code> and run <code>pipeline.py run &lt;scene&gt;</code>. "
     "You get a Gaussian splat and a collision mesh you can walk on in the browser. For georeferenced survey "
     "products such as LAS or GeoTIFF, use the <a href=\"/survey/\">survey lane</a> with the flight's telemetry.</p>"),
    ("what-is-gaussian-splatting", "What is 3D Gaussian Splatting?",
     "<p>A way to represent a scene as millions of small, coloured, semi-transparent 3D blobs (Gaussians) that are "
     "optimised until rendering them from each camera reproduces the photos. It renders in real time and looks "
     "photographic, but it has no surfaces, which is why this pipeline builds a separate collision mesh and walkable "
     "ground from it. The method is from Kerbl et al., 2023; training here uses "
     "<a href=\"https://github.com/nerfstudio-project/gsplat\">gsplat</a>.</p>"),
    ("vram", "How much VRAM does 3D Gaussian Splatting need here?",
     "<p>It was developed on 6 GB. Training measures free VRAM and sizes its own budget, so a smaller card trains a "
     "smaller model instead of failing. In the measured drone run the trainer reported 1.67 GiB in use.</p>"),
    ("how-long", "How long does a reconstruction take?",
     "<p>For the measured 12-second drone clip on an RTX 3050 6 GB laptop GPU at <code>--quality high</code>, the "
     "whole run took 18 min 16 s, of which training was 13 min 38 s for 15,000 steps. <code>--quality smoke</code> "
     "runs every step in minutes for a shakedown.</p>"),
    ("phone", "Does it work with an iPhone or Android video?",
     "<p>Yes. Any video works. The built-in capture page can also record AR pose priors, which help COLMAP register "
     "footage that plain structure-from-motion gives up on. See the <a href=\"/capture-guide/\">capture guide</a>.</p>"),
    ("formats-in", "Which video formats can I use?",
     "<p>One video (<code>.mp4</code>, <code>.mov</code>, <code>.webm</code>, <code>.mkv</code> and others) or "
     "several clips of the same place, optionally with phone AR pose logs or a Record3D export.</p>"),
    ("linux-mac", "Does it run on Linux or macOS?",
     "<p>Not today. The vendored COLMAP and ffmpeg builds and the pinned gsplat wheel are for Windows x86-64, and "
     "training needs an NVIDIA GPU with CUDA 12.4.</p>"),
    ("free", "Is it free, and does it upload my footage?",
     "<p>It is free and open source under the MIT license. Reconstruction runs on your own machine; there is no "
     "account and no upload.</p>"),
    ("engines", "Can I use the result in Unity, Unreal Engine or Blender?",
     "<p>The splat is a standard <code>.ply</code> and the collider is a standard <code>.glb</code>, so anything "
     "that reads those formats can load them. The survey lane also writes OBJ, FBX and glTF meshes, and the Twin "
     "mode packages a model for Unity, Unreal or Cesium.</p>"),
    ("vs-nerfstudio-odm", "How is this different from nerfstudio or OpenDroneMap?",
     "<p>Those are excellent at what they do: nerfstudio for training and research on radiance fields, OpenDroneMap "
     "for aerial survey products. This project's focus is the step after reconstruction: giving the result gravity, "
     "scale, collision and a walkable surface, and verifying that automatically. It builds on the same foundations "
     "(COLMAP and gsplat).</p>"),
    ("scale", "Is the scale of the model accurate?",
     "<p>Scale comes from a physical ruler: GPS telemetry when the flight has it, otherwise the camera's speed "
     "(<code>--speed-anchor</code>, a drone flies about 5 m/s) or height (<code>--height-anchor</code>, a walked "
     "phone is about 1.6 m). A monocular depth model checks that ruler independently and reports disagreement. "
     "That is good enough to walk and to estimate; it is not a survey.</p>"),
    ("gcp", "Do I need ground control points?",
     "<p>Not for a walkable world. For survey-grade accuracy you would, and that path has not been validated yet: no "
     "flight with surveyed checkpoints has been run through it.</p>"),
    ("colmap-crash", "COLMAP exits with a stack buffer overrun. What is wrong?",
     "<p>The Git LFS file is still a pointer. Run <code>git lfs install</code> then <code>git lfs pull</code>: "
     "COLMAP's 313 MB CUDA provider is stored in LFS.</p>"),
    ("cite", "How do I cite this project?",
     "<p>Use the <b>Cite this repository</b> button on <a href=\"" + REPO + "\">GitHub</a>, which generates BibTeX "
     "and APA from <code>CITATION.cff</code>.</p>"),
]

# ---------------------------------------------------------------------------
# Page bodies
# ---------------------------------------------------------------------------


def home():
    flow = "".join(f"<li><b>{esc(a)}</b><span>{esc(b)}</span></li>" for a, b in FLOW)
    shots = [
        ("explore", "Explore mode: the drone's solved flight path and point overlay on the Gaussian splat", "<b>Explore.</b> The solved flight path over the splat."),
        ("measure", "Measure mode: taking a height by clicking the foot and top of a boulder", "<b>Measure.</b> Heights, distances, areas and volumes."),
        ("inspect", "Inspect mode: the original drone photos that observed a selected point", "<b>Inspect.</b> Every source photo that saw a spot."),
        ("heritage", "Inspect mode: a local relief map draped over the reconstructed site", "<b>Relief.</b> Local relief for heritage and terrain."),
        ("operations", "Operations mode: a drivable access route drawn across the scanned terrain", "<b>Operations.</b> A route a vehicle can still drive."),
        ("mission", "Mission mode: route exposure analysis with visible and hidden ground", "<b>Mission.</b> What an observer sees of the way in."),
        ("plan", "Plan mode: swipe comparison of the existing site against a proposed building", "<b>Plan.</b> A proposed building, swiped against what exists."),
        ("walk", "Walk mode: first-person view among the reconstructed boulders", "<b>Walk.</b> First person, on the collision mesh."),
    ]
    gallery = "".join(shot(k, a, c, "/ground-control-station/#" + ("inspect" if k == "heritage" else k)) for k, a, c in shots)
    apps = "".join(f'<a class="card" href="/applications/{a["slug"]}/"><h3>{esc(a["short"])}</h3>'
                   f'<p class="muted small">{esc(a["questions"][0])}</p><span class="more">Read more →</span></a>' for a in APPS)
    return f"""
<section class="hero"><div class="wrap hero-grid">
  <div>
    <p class="eyebrow">Open source · MIT · Windows + NVIDIA GPU</p>
    <h1>Turn one drone or phone video into a 3D world you can walk through</h1>
    <p class="lede">COLMAP structure-from-motion, 3D Gaussian Splatting, metric scale, gravity and a collision mesh,
    checked by an automated gate and walked by a headless character before you open it. Developed and measured on a
    6&nbsp;GB laptop GPU.</p>
    {cta(btn("/demo/", PLAY_ICON + " Watch the 4:40 demo", "primary"), GITHUB_BTN, btn("/install/", "Install"))}
  </div>
  <a class="hero-media" href="/demo/" aria-label="Watch the demo video: Real or Rendered? A 3D world built from one drone video">
    {img("poster", "A real drone video frame beside a 3D Gaussian Splatting render of the same view, reconstructed from one 12 second clip", "(max-width: 900px) 100vw, 560px", eager=True)}
    <span class="play"><span>{PLAY_ICON} Real or rendered? · 4:40</span></span>
  </a>
</div></section>

<section><div class="wrap">
  <div class="section-head"><h2>Measured, not promised</h2>
  <p>One 12-second drone clip (1280×720) on an RTX 3050 6&nbsp;GB. Every number is read from that run's own logs.</p></div>
  {stats([("72 / 72", "cameras solved by COLMAP, first attempt"), ("13 min 38 s", "to train 15,000 steps of Gaussian Splatting"),
          ("18 min 16 s", "for the whole run, video to world"), ("65.4 m", "walked by the autopilot, 0 falls")])}
  <p class="small muted" style="margin-top:14px">The walk was re-run the day after the timed build, against the same build. <a href="/results/">Every number, its log file and its caveat →</a></p>
</div></section>

<section><div class="wrap split">
  <div>
    <p class="eyebrow">Try it</p>
    <h2>Real or rendered?</h2>
    <p class="lede">One of these is frame 41 of the drone video. The other was rendered from the 3D model built from that video, at the same camera.</p>
    <p class="muted">The model was trained with frame 41 included, so this shows how faithfully it reproduces a view it learned from, not a view it never saw.</p>
    <p><a class="btn" href="/real-or-rendered/">Ten more pairs →</a></p>
  </div>
  <div class="round" data-real="b">
    <div class="imgs">
      <figure>{img("quiz-a", "Image A: either a real drone frame or a 3D Gaussian Splatting render", "(max-width: 860px) 50vw, 290px")}<figcaption>A</figcaption></figure>
      <figure>{img("quiz-b", "Image B: either a real drone frame or a 3D Gaussian Splatting render", "(max-width: 860px) 50vw, 290px")}<figcaption>B</figcaption></figure>
    </div>
    <div class="bar"><span class="q">Which one is real?</span>
      <button type="button" data-pick="a">A is real</button><button type="button" data-pick="b">B is real</button>
      <p class="verdict" hidden data-answer="B is the real drone frame. A is the render from the 3D model."></p>
    </div>
  </div>
</div></section>

<section><div class="wrap">
  <div class="section-head"><h2>What happens to your video</h2>
  <p>Twenty-six steps; the ones a clip does not need are skipped. Every step logs to <code>work/&lt;scene&gt;/logs/</code>.</p></div>
  <ol class="steps">{flow}</ol>
  {cta(btn("/how-it-works/", "How it works, step by step →"))}
</div></section>

<section><div class="wrap">
  <div class="section-head"><h2>Four problems a render-only pipeline never solves</h2>
  <p>A splat that looks photographic but has no floor, no scale and no collision is a screensaver.</p></div>
  <div class="grid g2">
    <div class="card"><h3>Reconstructions have no scale</h3><p class="muted">Scale comes from a physical ruler: GPS telemetry, the drone's speed or the phone's height, checked by a monocular depth model that reports disagreement instead of rewriting it.</p></div>
    <div class="card"><h3>Splats are not colliders</h3><p class="muted">Gaussians have no surfaces. The pipeline voxelises the splat into a collision shell, builds two candidate grounds, and ships the one the autopilot walks further on.</p></div>
    <div class="card"><h3>VRAM is not a setting</h3><p class="muted">Training reads the GPU memory free at that moment and sizes frame resolution and Gaussian count to fit, so a 6&nbsp;GB card finishes.</p></div>
    <div class="card"><h3>“It walked 65 m” means nothing if it floated</h3><p class="muted">Every build can be walked headlessly, with ground contact sampled every 0.5 s and falls counted.</p></div>
  </div>
</div></section>

<section><div class="wrap">
  <div class="section-head"><h2>Measure, inspect and plan on the scan</h2>
  <p>The Ground Control Station: a Next.js console with nine modes. Frames from the demo film, screen recordings, not mock-ups.</p></div>
  <div class="grid g4">{gallery}</div>
  {cta(btn("/ground-control-station/", "All nine modes and every tool →"))}
</div></section>

<section><div class="wrap">
  <div class="section-head"><h2>Eight application profiles</h2>
  <p>The scan is the same; the analyses, products and acceptance checks change with what it is for.</p></div>
  <div class="grid g4">{apps}</div>
</div></section>

<section><div class="wrap split">
  <div>
    <h2>Two lanes in one repository</h2>
    <p class="muted">They share capture and structure-from-motion and produce different things. Their numbers are never mixed.</p>
    {table(["", "Splat lane", "Survey lane"], [
        ["Produces", "Gaussian splat, collision mesh, walkable viewer", "Dense cloud, mesh, georeferenced deliverables"],
        ["Formats", "<code>.ply</code> splat, <code>.glb</code> collider", "LAS, GeoTIFF, OBJ, PLY, glTF, FBX"],
        ["Status", "Measured on real footage", "Implemented and unit-tested; checkpoint accuracy not measured yet"]])}
    <p><a href="/survey/">The survey lane →</a></p>
  </div>
  <div>
    <h2>Quick start</h2>
    <p class="muted">Windows 10/11, an NVIDIA GPU, Python 3.12 and 3.10, Node 18+, Git with Git LFS.</p>
    {code('''git clone https://github.com/krisgarg25/Drone_Phone_video_to_playable_3d_world.git
cd Drone_Phone_video_to_playable_3d_world
git lfs pull
python scripts/bootstrap.py --with-train
.venv\\Scripts\\python.exe pipeline.py run myscene''')}
    <p><a href="/install/">Full install guide and troubleshooting →</a></p>
  </div>
</div></section>

<section><div class="narrow" style="text-align:center">
  <h2>Free, open source, and honest about its limits</h2>
  <p class="lede" style="margin-inline:auto">MIT licensed. Windows and NVIDIA only today. Survey accuracy against checkpoints is not measured yet, and the site says so wherever it matters.</p>
  {cta(GITHUB_BTN, STAR_BTN, btn("/faq/", "FAQ"))}
</div></section>
"""


def demo():
    chips = "".join(f'<li><button type="button" data-seek="{s}"><time datetime="PT{s // 60}M{s % 60}S">{ts(s)}</time>{esc(n)}</button></li>'
                    for s, n, _ in CHAPTERS)
    notes = "".join(f'<h3 id="t{s}"><a href="?t={s}" data-seek="{s}"><time>{ts(s)}</time>{esc(n)}</a></h3><p>{esc(d)}</p>'
                    for s, n, d in CHAPTERS)
    return f"""
<section class="page-head"><div class="wrap">
  <p class="eyebrow">Demo film · 4 min 40 s</p>
  <h1>Real or rendered? A 3D world built from one drone video</h1>
  <p class="lede">A 12-second drone clip becomes a 3D world you can explore, measure, inspect, flood, plan on and walk.
  The last minute shows how the pipeline builds it, step by step, on one laptop.</p>
  <div class="player">
    <video controls playsinline preload="metadata" width="1280" height="720" data-chapters
      poster="{src('poster', 'jpg')}" aria-label="{esc(VIDEO_TITLE)}">
      <source src="{VIDEO_FILE}" type="video/mp4">
      <a href="{YT_URL}">Watch the demo on YouTube</a>.
    </video>
  </div>
  <p class="small muted" style="margin-top:12px">1280×720 · H.264 · also on <a href="{YT_URL}">YouTube</a> in 1080p.
  <a href="{VIDEO_FILE}" download>Download the MP4 (18 MB)</a>.</p>
</div></section>

<section><div class="wrap">
  <h2>Chapters</h2>
  <ol class="chapters">{chips}</ol>
</div></section>

<section><div class="narrow chapter-notes">
  <h2>What you see in each chapter</h2>
  {notes}
  <div class="note" style="margin-top:2em"><b>About the numbers on screen.</b> The film's on-screen figures come from the run recorded for it. The <a href="/results/">Results</a> page quotes the run whose logs are kept in the repository, with the file each number comes from.</div>
  {cta(btn("/how-it-works/", "How it works →"), btn("/ground-control-station/", "Every tool in the console →"), GITHUB_BTN)}
</div></section>
"""


def how_it_works():
    flow = "".join(f"<li><b>{esc(a)}</b><span>{esc(b)}</span></li>" for a, b in FLOW)
    steps = table(["#", "Step", "What it does"], [[str(i + 1), f"<code>{n}</code>", d] for i, (n, d) in enumerate(STEPS26)])
    controls = table(["Key", "Action", "Key", "Action"], [
        ["<kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd>", "Walk, or fly in drone mode", "<kbd>F</kbd>", "Toggle drone flight / ground walk"],
        ["<kbd>Shift</kbd>", "Run", "<kbd>C</kbd>", "Toggle first / third person"],
        ["<kbd>G</kbd>", "Gaussian splats on / off", "<kbd>X</kbd>", "Collision mesh wireframe"],
        ["<kbd>P</kbd>", "COLMAP camera frustums", "<kbd>O</kbd>", "Sparse tie points"],
        ["<kbd>V</kbd>", "Coverage overlay", "<kbd>T</kbd>", "Play the generated tour"],
        ["<kbd>[</kbd> <kbd>]</kbd>", "Step through source frames", "<kbd>R</kbd>", "Reset to spawn"]])
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">How it works</p>
  <h1>How a video becomes a walkable 3D world</h1>
  <p class="lede">The pipeline takes one <code>.mp4</code> from a drone or a phone through COLMAP structure-from-motion,
  gsplat 3D Gaussian Splatting, metric scale and gravity recovery, a voxel collision mesh, a walkable ground surface and
  an automated world gate. Then it proves the result by walking a character through it.</p>
</div></section>

<section><div class="narrow">
  <h2>The path, end to end</h2>
  <ol class="steps">{flow}</ol>
</div></section>

<section><div class="narrow">
  <h2>Four problems solved after the render</h2>
  <h3>1. Reconstructions have no scale</h3>
  <p>Structure-from-motion recovers a scene up to an unknown factor. Scale here comes from a physical ruler: GPS
  telemetry when the flight has it, otherwise how fast the camera moved (<code>--speed-anchor</code>, a drone flies
  about 5 m/s) or how high it was held (<code>--height-anchor</code>, a walked phone is about 1.6 m). A monocular depth
  model then checks that ruler independently and reports disagreement instead of quietly rewriting it.</p>
  <h3>2. Splats are not colliders</h3>
  <p>Gaussians have no surfaces. The pipeline voxelises the splat into a collision shell with
  <a href="https://github.com/playcanvas/splat-transform">splat-transform</a>, builds two candidate ground surfaces,
  routes on both, and ships the one the autopilot walks further on.</p>
  <figure class="shot">{img("collider", "Collision mesh wireframe under a walking character in the browser viewer", "(max-width: 820px) 100vw, 780px")}<figcaption>The collision mesh (<kbd>X</kbd>) under the walker: what you actually stand on.</figcaption></figure>
  <h3 style="margin-top:1.4em">3. VRAM is not a setting</h3>
  <p>Training reads the GPU memory free at that moment and sizes its frame resolution and Gaussian cap to fit. In the
  measured drone run, 3,000,000 Gaussians were requested and 1,115,861 allowed by 5.0 GiB of free VRAM, so a 6&nbsp;GB
  card finishes instead of running out of memory.</p>
  <h3>4. A walk that floated proves nothing</h3>
  <p>Every build can be walked headlessly, with ground contact sampled every 0.5 s and falls counted. The world gate runs
  14 checks first: is the world the right way up, is the spawn on the floor, is the walkable area big enough, is there
  headroom.</p>
</div></section>

<section><div class="narrow">
  <h2>All 26 pipeline steps</h2>
  <p class="muted">Steps marked <i>conditional</i> only run when the footage calls for them. Steps marked <i>advisory</i> can fail without failing the run. Every step appends to <code>work/&lt;scene&gt;/logs/&lt;nn&gt;-&lt;step&gt;.log</code>, and a step re-runs only if its inputs changed.</p>
  {steps}
</div></section>

<section><div class="narrow">
  <h2>Quality tiers and capture presets</h2>
  {table(["Tier", "Training steps", "Use"], [["<code>smoke</code>", "300", "Every step on the real reconstruction, in minutes"],
        ["<code>standard</code>", "12,000", "Everyday builds"], ["<code>high</code>", "15,000", "The default"],
        ["<code>ultra</code>", "45,000", "For 8 GB+ cards"]])}
  <p><code>--preset auto</code> diagnoses the footage and picks one of:</p>
  {pills(["room", "indoor_large", "outdoor_building", "drone", "drone_mapping", "object", "sky_heavy", "corridor"])}
</div></section>

<section><div class="narrow">
  <h2>The walkable browser viewer</h2>
  <p><code>pipeline.py view &lt;scene&gt;</code> serves the result in PlayCanvas: third-person walk, drone flight, first person and VR.</p>
  <figure class="shot">{img("viewer", "Third-person character walking on a Gaussian splat reconstruction in the PlayCanvas viewer", "(max-width: 820px) 100vw, 780px")}<figcaption>The viewer HUD: mode, distance walked, falls, and every overlay on a key.</figcaption></figure>
  <h3 style="margin-top:1.4em">Controls</h3>
  {controls}
</div></section>

<section><div class="narrow">
  <h2>What you get</h2>
  {ticks(["Gaussian splat (<code>.ply</code>)", "Collision mesh (<code>.glb</code>) and ground heightfield", "Navigation mesh",
          "Camera poses and sparse tie points", "A generated tour route", "Blinded real-vs-render A/B evidence",
          "A per-step report and logs"])}
  <h3>Built on</h3>
  {ticks(['<a href="https://colmap.github.io/">COLMAP</a>: structure-from-motion and multi-view stereo',
          '<a href="https://github.com/nerfstudio-project/gsplat">gsplat</a>: CUDA Gaussian Splatting rasterisation',
          '<a href="https://github.com/playcanvas/engine">PlayCanvas</a> and <a href="https://github.com/playcanvas/splat-transform">splat-transform</a>: the web engine and the collider voxeliser',
          '<a href="https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/">3D Gaussian Splatting for Real-Time Radiance Field Rendering</a>, Kerbl, Kopanas, Leimkühler and Drettakis, 2023'])}
  {cta(btn("/install/", "Install it →", "primary"), btn("/results/", "Measured results →"))}
</div></section>
"""


def results():
    drone = table(["Stage", "Result", "Source"], DRONE_ROWS)
    phone = table(["Stage", "Result"], PHONE_ROWS)
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">Results</p>
  <h1>Measured results: drone and phone scans on a 6&nbsp;GB GPU</h1>
  <p class="lede">Every number below was read from a run's own logs on disk, and each row names the file. Where a
  result has a caveat, the caveat is in the table.</p>
</div></section>

<section><div class="narrow">
  <h2>Drone scene: one 12-second clip</h2>
  <p class="muted">1280×720 video on an RTX 3050 6&nbsp;GB laptop GPU, <code>--quality high</code>. Paths are inside <code>work/&lt;scene&gt;/</code>.</p>
  {drone}
  <div class="note">{DRONE_CAVEAT}</div>
  <p>In the same run the trainer reported 1.67 GiB of VRAM in use.</p>
</div></section>

<section><div class="narrow">
  <h2>Phone scene: a 139-second handheld room scan</h2>
  <p class="muted">Recorded with AR pose priors from the phone.</p>
  {phone}
</div></section>

<section><div class="narrow">
  <h2>Can you tell which one is real?</h2>
  <p>Top: a frame from the drone video. Bottom: the splat, rendered from the same camera. Ten of these stacks are
  generated per scene with the labels hidden, and the answer key is kept in a separate file in <code>results/</code>.
  This pair comes from an earlier build of the same clip.</p>
  <figure class="shot" style="max-width:560px">{img("ab-labeled", "Blinded A/B comparison: real drone frame above, 3D Gaussian Splatting render from the same camera pose below", "(max-width: 600px) 100vw, 560px")}<figcaption>Labelled after the test: real drone frame above, gsplat render below.</figcaption></figure>
  {cta(btn("/real-or-rendered/", "Take the ten-pair test →", "primary"))}
</div></section>

<section><div class="narrow">
  <h2>What these numbers do not show</h2>
  {ticks(["<b>Survey accuracy.</b> The georeferencing and evaluation code is tested on synthetic data. No flight with surveyed checkpoints has been run through it yet.",
          "<b>Scale is a ruler, not a survey.</b> Without GPS telemetry or pose priors, metric scale rests on an assumed flight speed or camera height.",
          "<b>Two builds on disk.</b> These results come from the two scene builds whose logs are kept. Earlier benchmark scenes were pruned and are not quoted.",
          "<b>Training PSNR is not accuracy.</b> It says how well the model reproduces the photos it learned from, not how true its geometry is."])}
  <p>What is built, what is only tested and what is still open is tracked line by line in the repository's
  <a href="{REPO}/blob/main/docs/GAPS_AND_OPTIMIZATIONS.md">gaps document</a> and
  <a href="{REPO}/tree/main/docs/readiness">readiness evidence</a>.</p>
</div></section>
"""


def quiz():
    import json
    import pathlib
    key = json.loads((pathlib.Path(__file__).resolve().parent.parent / "results" / "pair_key_rocks.json").read_text())
    rounds = []
    for i, k in enumerate(key[:10]):
        real = "top" if k["A"] == "REAL" else "bottom"
        render = "bottom" if real == "top" else "top"
        t = k.get("t_sec", 0)
        answer = (f"The {real} half is the real drone frame ({k['real_file'].split('/')[-1]}, {t:.1f} s into the clip); "
                  f"the {render} half is the Gaussian Splatting render from the same camera.")
        rounds.append(f"""
  <div class="round" data-real="{real}" id="pair-{i + 1}">
    <div class="stack">{img(f"ab{i}", f"Pair {i + 1}: two views of the same boulders from the same camera, one real and one rendered", "(max-width: 680px) 100vw, 640px")}</div>
    <div class="bar"><span class="q">Pair {i + 1} of 10</span>
      <button type="button" data-pick="top">Top is real</button><button type="button" data-pick="bottom">Bottom is real</button>
      <p class="verdict" hidden data-answer="{esc(answer)}"></p>
    </div>
  </div>""")
    answers = "".join(f"<li>Pair {i + 1}: {'top' if k['A'] == 'REAL' else 'bottom'} is real</li>" for i, k in enumerate(key[:10]))
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">The test</p>
  <h1>Real or rendered? Spot the Gaussian Splatting render</h1>
  <p class="lede">Ten pairs from one 12-second drone clip. In each, one half is a real video frame and the other is a 3D
  Gaussian Splatting render from the same camera. Pick the real one.</p>
  <p>Score: <span class="score" data-score>0 / 0</span></p>
</div></section>

<section><div class="narrow quiz">{"".join(rounds)}</div></section>

<section><div class="narrow">
  <h2>How the pairs are made</h2>
  <p>The <code>evals</code> step renders the trained splat offline at ten evaluation poses spread across the clip. The
  <code>pairs</code> step stacks each render with the real frame from the same pose, flips a coin for the order, and
  writes the answer key to a separate file (<code>results/pair_key_&lt;scene&gt;.json</code>) so whoever judges them
  cannot see it.</p>
  <p>The model was trained on frames from this clip, so this tests how faithfully it reproduces views it learned from.
  Look at the far tree line and the sky: that is where renders tend to soften first.</p>
  <details class="card"><summary>Show all answers</summary><ul>{answers}</ul></details>
  {cta(btn("/demo/", "Watch the film →", "primary"), btn("/results/", "Measured results →"))}
</div></section>
"""


def gcs():
    blocks = []
    for mid, name, key, summary, items in MODES:
        pic = (f'<figure class="shot" style="margin-bottom:18px">{img(key, f"{name} mode in the Ground Control Station", "(max-width: 820px) 100vw, 780px")}'
               f'<figcaption><b>{name}.</b> A frame from the demo film.</figcaption></figure>') if key else ""
        extra = ""
        if mid == "inspect":
            extra = f'<figure class="shot" style="margin-bottom:18px">{img("heritage", "Inspect mode heritage tools: a local relief map draped over the reconstructed site", "(max-width: 820px) 100vw, 780px")}<figcaption><b>Relief.</b> Local relief draped on the model.</figcaption></figure>'
        blocks.append(f'<section id="{mid}"><div class="narrow"><h2>{name}</h2><p class="lede">{esc(summary)}</p>{pic}{extra}{tasks(items)}</div></section>')
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">Ground Control Station</p>
  <h1>Measure, inspect and plan on a 3D scan from one video</h1>
  <p class="lede">A Next.js 16 + React 19 console over the reconstruction backend. It follows one design rule: every
  reading comes from the backend, and a value the server did not report is shown as “not evaluated”, never as a
  plausible number.</p>
  {pills([m[1] for m in MODES])}
  {code('''# terminal 1: the backend
.venv\\Scripts\\python.exe _serve.py 8137 .

# terminal 2: the console, at http://localhost:3000
cd groundcontrol
npm install
npm run dev''')}
</div></section>
{"".join(blocks)}
<section><div class="narrow">
  <h2>Pick a profile for the job</h2>
  <p class="muted">Each <a href="/applications/">application profile</a> opens the modes, analyses and deliverables its work needs.</p>
  {cta(btn("/applications/", "Eight application profiles →", "primary"), btn("/demo/", "See it in the film →"))}
</div></section>
"""


def apps_hub():
    cards = "".join(
        f'<a class="card" href="/applications/{a["slug"]}/"><h3>{esc(a["name"])}</h3><p class="muted">{esc(a["lead"])}</p>'
        f'<p class="small">{esc(" · ".join(TAB_NAMES[t] for t in APP_TABS[a["id"]]))}</p><span class="more">Read more →</span></a>'
        for a in APPS)
    rows = [[f'<a href="/applications/{a["slug"]}/">{esc(a["short"])}</a>', " ".join(f"<code>{p}</code>" for p in a["presets"]),
             esc(", ".join(FORMAT_NAMES[f] for f in a["products"]))] for a in APPS]
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">Applications</p>
  <h1>One drone video, eight kinds of work</h1>
  <p class="lede">Profiles are defined once in <code>scripts/applications.py</code> and selected with
  <code>--application</code>. Each picks the capture presets, the analyses, the console modes, the deliverables and the
  acceptance checks for its job. A finished run records what it was built for.</p>
</div></section>
<section><div class="wrap"><div class="grid g2">{cards}</div></div></section>
<section><div class="narrow">
  <h2>Presets and deliverables at a glance</h2>
  {table(["Profile", "Capture presets", "Deliverables it asks for"], rows)}
  <p class="muted">The flight pattern suggests a profile: an orbit suggests urban planning, inspection, digital twins or
  archaeology; a grid suggests construction, disaster or archaeology; a corridor suggests border mapping, reconnaissance
  or inspection. It is a suggestion, never a silent choice.</p>
  <div class="note"><b>Status.</b> The console tools on these pages are built and covered by the repository's fast test
  suites. Accuracy against surveyed checkpoints has not been measured yet, so no profile claims survey-grade results.</div>
</div></section>
"""


def app_page(a):
    q = ticks([esc(x) for x in a["questions"]])
    tabs = " · ".join(f'<a href="/ground-control-station/#{ {"layers": "explore", "ops": "operations"}.get(t, t) }">{TAB_NAMES[t]}</a>' for t in APP_TABS[a["id"]])
    prods = ticks([esc(FORMAT_NAMES[p]) for p in a["products"]])
    checks = ticks([esc(c[0].upper() + c[1:]) for c in a["checks"]])
    others = "".join(f'<li><a href="/applications/{o["slug"]}/">{esc(o["short"])}</a></li>' for o in APPS if o is not a)
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">Application profile · <code>--application {a["id"]}</code></p>
  <h1>{esc(a["name"])} from drone video</h1>
  <p class="lede">{esc(a["lead"])}</p>
  <figure class="shot">{img(a["img"], f'{a["short"]}: Ground Control Station working on a 3D scan from one drone video', "(max-width: 820px) 100vw, 780px", eager=True)}<figcaption>{esc(a["short"])}: the console on a scan of one 12-second drone clip.</figcaption></figure>
</div></section>

<section><div class="narrow">
  <h2>Who it is for</h2>
  <p>{esc(a["who"])}</p>
  <h2 style="margin-top:1.2em">Questions it answers</h2>
  {q}
</div></section>

<section><div class="narrow">
  <h2>Tools in the console</h2>
  <p class="muted">Described the way the app describes them. Modes this profile opens: {tabs}.</p>
  {tasks(a["tools"])}
</div></section>

<section><div class="narrow">
  <h2>Capture and deliverables</h2>
  <p>Fly it as {"an" if a["flight"] == "orbit" else "a"} <b>{a["flight"]}</b>. Capture presets this profile accepts:</p>
  {pills(a["presets"])}
  <p>Deliverables it asks for:</p>
  {prods}
  {code(f"survey.py prepare mysite --application {a['id']}" if False else f".venv\\Scripts\\python.exe pipeline.py run mysite --application {a['id']}")}
</div></section>

<section><div class="narrow">
  <h2>What would prove it</h2>
  <p>The acceptance checks this profile defines for a real flight:</p>
  {checks}
  <div class="note"><b>Status, plainly.</b> The tools above are in the console and covered by fast test suites. Checks
  that need surveyed checkpoints have not been run yet, so treat measurements as estimates until they are. See
  <a href="/results/">what has been measured</a>.</div>
</div></section>

<section><div class="narrow">
  <h2>Other profiles</h2>
  <ul class="ticks">{others}</ul>
  {cta(btn("/demo/", PLAY_ICON + " Watch the demo", "primary"), btn("/install/", "Install"), GITHUB_BTN)}
</div></section>
"""


def survey():
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">Survey lane</p>
  <h1>Georeferenced deliverables from drone video: LAS, GeoTIFF, OBJ, PLY, glTF, FBX</h1>
  <p class="lede">The second lane shares capture and structure-from-motion with the splat lane and produces a dense
  cloud, a mesh and georeferenced deliverables with a coordinate reference system and vertical datum.</p>
  <div class="note"><b>Status.</b> Implemented and unit-tested. <b>Metric accuracy against surveyed checkpoints has not
  been measured yet.</b> The georeferencing and evaluation code is tested on synthetic data; no flight with surveyed
  checkpoints has been run through it.</div>
</div></section>

<section><div class="narrow">
  <h2>Four commands</h2>
  {code('''python survey.py prepare     <scene>
python survey.py reconstruct <scene>
python survey.py align       <scene>
python survey.py evaluate    <scene>''')}
  <p>Judged by checkpoint error against surveyed truth, unaligned, on withheld checkpoints. Not by PSNR, not by collider checks and not by GPS residuals.</p>
</div></section>

<section><div class="narrow">
  <h2>Deliverables</h2>
  {table(["Format", "What it holds"], [
      ["LAS", "The dense point cloud, georeferenced"], ["GeoTIFF", "Orthomosaic and elevation rasters"],
      ["OBJ", "Textured mesh"], ["PLY", "Point cloud or mesh"], ["glTF / GLB", "Mesh for the web and engines"],
      ["FBX", "Mesh for game engines and DCC tools"]])}
  <p class="muted">OBJ, glTF and FBX are round-trip tested only: no external validator has checked them yet.</p>
</div></section>

<section><div class="narrow">
  <h2>Analyses on measured clouds</h2>
  <p><code>ops.py</code> adds change detection, volumes, cut and fill against a design surface, damage grading, corridor
  products and tiling. The Ground Control Station's <a href="/ground-control-station/#operations">Operations</a> and
  <a href="/ground-control-station/#twin">Twin</a> modes put them in front of you.</p>
  <h2 style="margin-top:1.2em">Splat lane or survey lane?</h2>
  {table(["", "Splat lane", "Survey lane"], [
      ["Entry point", "<code>pipeline.py run &lt;scene&gt;</code>", "<code>survey.py prepare / reconstruct / align / evaluate &lt;scene&gt;</code>"],
      ["Produces", "Gaussian splat, collision mesh, walkable viewer", "Dense cloud, mesh, georeferenced deliverables"],
      ["Judged by", "World gate, walk test, blinded A/B", "Checkpoint error against surveyed truth"],
      ["Status", "Measured on real footage", "Implemented and unit-tested; accuracy not measured yet"]])}
  {cta(btn("/applications/", "Application profiles →", "primary"), btn("/results/", "What has been measured →"))}
</div></section>
"""


def capture_guide():
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">Capture guide</p>
  <h1>How to film a drone or phone video for 3D reconstruction</h1>
  <p class="lede">Structure-from-motion and Gaussian Splatting can only rebuild what the camera saw from more than one
  place. One continuous take, slow and steady, moving in arcs.</p>
</div></section>

<section><div class="narrow">
  <h2>The rules that matter most</h2>
  {ticks(["<b>Arcs and orbits, never pans.</b> Step sideways while you turn. A pure rotation gives structure-from-motion nothing to triangulate, and standing still and panning is the one move that actively poisons the solve.",
          "<b>Three passes at different heights</b> for anything with vertical surfaces: waist height, raised above your head, and low at knee height.",
          "<b>Slow, steady speed.</b> Roughly a slow walk. If the footage looks fast at 8×, it is too fast.",
          "<b>Overlap generously:</b> 60–70% or more between successive views, and circle each corner with half an orbit.",
          "<b>Lock exposure and focus</b> if the app allows it. Rolling exposure shifts colours between frames and hurts matching.",
          "<b>Good light.</b> AR tracking and structure-from-motion both degrade in the dark."])}
</div></section>

<section><div class="narrow">
  <h2>Drone footage</h2>
  <p>Orbit the subject rather than flying straight past it, and keep the speed steady: when the flight log has no GPS,
  the pipeline can take scale from the drone's speed (<code>--speed-anchor</code>, about 5 m/s by default). For mapping
  a site, a grid suits construction and disaster work, and a corridor suits borders and power lines. The measured demo
  scene was a single 12-second orbit at 1280×720, and COLMAP registered all 72 keyframes.</p>
  <h2 style="margin-top:1.2em">Phone footage</h2>
  <p>Hold the phone one way for the whole room and leave the lens on <b>Auto (widest)</b> unless the room is tiny: a wide
  lens puts more of the room in each frame, and frames that share more of the same wall are what the solver matches on.
  A typical good length is <b>1.5–4 minutes per room</b>; the pipeline wants roughly 100–400 keyframes after thinning.</p>
</div></section>

<section><div class="narrow">
  <h2>Record with AR pose priors</h2>
  <p>ARCore and ARKit track the camera in metres. Fed to COLMAP as pose priors, those positions let weak-parallax
  segments register, link several clips into one world, and let one systematic walk cover every corner.</p>
  {table(["Without priors", "With priors"], [["Spin-in-place segments dropped or distorted", "Registered via metric translation"],
        ["Each clip solved alone, scale per clip", "Clips linked in one reconstruction"],
        ["Coverage limited by parallax-friendly motion", "Full room in one walk"]])}
  <p>The repository's own capture page records them. Start it and open the HTTPS link it prints on a phone on the same Wi-Fi:</p>
  {code(".venv\\Scripts\\python.exe pipeline.py mobile")}
  <p>The page records 720p at 8 Mbps with a light guide over the video (framing lines, a reticle, a <i>move sideways</i>
  nudge when motion is mostly rotation) and shows coverage on an inset map, never over the image, so nothing it draws can
  become a false feature. Pose logs from ARCore logger apps (CSV or JSONL) and iPhone <b>Record3D</b> exports work too.</p>
  {code('''videos/myscene/walk1.mp4
videos/myscene/walk1_poses.jsonl
videos/myscene/walk2.mp4
videos/myscene/walk2_poses.csv''')}
</div></section>

<section><div class="narrow">
  <h2>When a capture fails</h2>
  {table(["Symptom", "Likely cause", "Fix"], [
      ["Run stops at <code>colmap</code>: only N of M keyframes solved", "The take gave SfM no baseline: spun in place, or one subject from one spot", "Re-walk it in arcs; keep one hold"],
      ["No priors matched", "A pose log paired with the wrong clip", "Name logs like their clip, or pass <code>--video</code> and <code>--poses</code> in the same order"],
      ["Cameras sit far from the priors, scene warped", "AR tracking drifted during the take", "Re-record, or loosen trust with a higher <code>--prior-std</code> (default 0.15 m)"],
      ["Narrow field of view (under ~55° across)", "The AR scan is recording through a telephoto lens", "Walk slower and further from the walls"],
      ["Phone cannot open the capture page", "Plain HTTP or a different network", "Use the <code>https://</code> link, accept the self-signed certificate, same network"]])}
  <p>Diagnose footage without reconstructing it: <code>pipeline.py scan &lt;scene&gt;</code>.</p>
  {cta(btn("/install/", "Install and run it →", "primary"), btn("/faq/", "FAQ"))}
</div></section>
"""


def install():
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">Install</p>
  <h1>Install and quick start</h1>
  <p class="lede">Windows 10/11, an NVIDIA GPU with CUDA 12.4, Python 3.12 and 3.10, Node 18+, and Git with Git LFS.
  Developed and measured on an RTX 3050 6&nbsp;GB laptop.</p>
</div></section>

<section><div class="narrow">
  <h2 id="clone">1. Clone and pull LFS</h2>
  {code('''git clone https://github.com/krisgarg25/Drone_Phone_video_to_playable_3d_world.git
cd Drone_Phone_video_to_playable_3d_world
git lfs pull''')}
  <div class="note"><b>Do not skip <code>git lfs pull</code>.</b> COLMAP's 313 MB CUDA provider is stored in LFS, and without it COLMAP exits with a stack buffer overrun.</div>
  <h2 id="bootstrap">2. Bootstrap</h2>
  {code("python scripts/bootstrap.py --with-train")}
  <p>This creates <code>.venv</code> (Python 3.12, the pipeline) and <code>.venv310</code> (Python 3.10, PyTorch + gsplat
  for CUDA 12.4), installs the Node collider tool and downloads Chromium for the walk test.</p>
  <h2 id="doctor">3. Check the toolchain</h2>
  {code(".venv\\Scripts\\python.exe pipeline.py doctor")}
  <h2 id="run">4. Run your first video</h2>
  <p>Put a video at <code>videos\\myscene\\clip.mp4</code>, then:</p>
  {code(".venv\\Scripts\\python.exe pipeline.py run myscene")}
  <h2 id="view">5. Walk it</h2>
  {code(".venv\\Scripts\\python.exe pipeline.py view myscene")}
</div></section>

<section><div class="narrow">
  <h2>Commands</h2>
  {table(["Command", "What it does"], [
      ["<code>pipeline.py run &lt;scene&gt;</code>", "Full pipeline. Resumable: a step re-runs only if its inputs changed."],
      ["<code>pipeline.py run &lt;scene&gt; --quality smoke</code>", "Every step on the real reconstruction, in minutes."],
      ["<code>pipeline.py scan &lt;scene&gt;</code>", "Diagnose footage without reconstructing."],
      ["<code>pipeline.py status &lt;scene&gt;</code>", "Per-step completion state."],
      ["<code>pipeline.py view &lt;scene&gt;</code>", "Serve and open the walkable viewer."],
      ["<code>pipeline.py mobile</code>", "Serve the phone capture page over HTTPS and print its link."],
      ["<code>pipeline.py doctor</code>", "Toolchain health check with a fix for each problem found."],
      ["<code>mvp.bat</code>", "Open the dashboard: run, view and capture from one page."]])}
  <p>Quality tiers: <code>smoke</code> (300 steps), <code>standard</code> (12k), <code>high</code> (15k, default),
  <code>ultra</code> (45k, for 8 GB+). <a href="/how-it-works/#presets">Capture presets</a> are picked by
  <code>--preset auto</code>.</p>
  <h2 style="margin-top:1.2em">The Ground Control Station</h2>
  {code('''.venv\\Scripts\\python.exe _serve.py 8137 .
cd groundcontrol && npm install && npm run dev''')}
  <h2 style="margin-top:1.2em">Tests</h2>
  {code(".venv\\Scripts\\python.exe tests\\check_all.py")}
  <p>64 fast suites with more than 1,000 test functions cover the scenario engine, capture diagnostics, the collider, the
  world gate and the survey modules. None of them need a GPU, and CI runs them on Windows on every push. Anything that
  needs an NVIDIA GPU or a real reconstruction is <code>python tests/test_e2e.py</code>, run locally.</p>
</div></section>

<section><div class="narrow">
  <h2>Troubleshooting</h2>
  {table(["Symptom", "Fix"], [
      ["COLMAP exits with <code>stack buffer overrun</code> / <code>0xC0000409</code>", "The LFS file is still a pointer. Run <code>git lfs install</code> then <code>git lfs pull</code>."],
      ["Warnings about spaces in the path", "Clone to a path without spaces, such as <code>C:\\Projects\\Drone3D</code>."],
      ["<code>splat-transform not installed</code>", "Run <code>npm install</code> inside <code>tools/</code>, or re-run <code>scripts/bootstrap.py</code>."],
      ["Port 8137 already in use", "Another <code>_serve.py</code> is running. Stop it, or pass a different port."],
      ["<code>train</code> reports no CUDA", "Re-run <code>python scripts/bootstrap.py --with-train</code> and check <code>nvidia-smi</code>."],
      ["The phone cannot open the capture page", "Use the <code>https://</code> link, accept the self-signed certificate warning, and keep both devices on the same network."]])}
  <p><code>pipeline.py doctor</code> checks all of these and names the fix.</p>
  {cta(btn("/capture-guide/", "How to film for it →", "primary"), GITHUB_BTN)}
</div></section>
"""


def faq():
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">FAQ</p>
  <h1>Questions about turning video into a 3D world</h1>
  <p class="lede">GPUs and VRAM, phones, formats, engines, scale and how this compares with other tools.</p>
</div></section>
<section><div class="narrow">{faq_block(FAQ)}
  {cta(btn("/install/", "Install →", "primary"), btn(REPO + "/issues", "Ask on GitHub"))}
</div></section>
"""


def about():
    return f"""
<section class="page-head"><div class="narrow">
  <p class="eyebrow">About</p>
  <h1>About Video to 3D</h1>
  <p class="lede">An open-source pipeline that takes one drone or phone video to a walkable, measurable 3D world, and a
  console for working on the result. Built and measured by <a href="{GITHUB_USER}">Kris Garg</a>.</p>
</div></section>

<section><div class="narrow">
  <h2>Measured, not promised</h2>
  <p>Every number on this site and in the README was read from a run's own logs, and each one names the file it came
  from. Where a result has a caveat, the caveat sits next to it. Planned features are not described as shipped, and the
  survey lane's accuracy is labelled unmeasured until a flight with surveyed checkpoints has been run through it.</p>
  <h2 style="margin-top:1.2em">Who builds it</h2>
  <p><b>Kris Garg</b> develops the pipeline, the Ground Control Station and the demo film. Code and issues are on
  <a href="{GITHUB_USER}">GitHub</a>; the film is on <a href="{YT_CHANNEL}">YouTube</a>. Also by Kris Garg:
  <a href="https://stickersearch.krisgarg.in/">Sticker Search</a>, an Android app for finding WhatsApp stickers.</p>
</div></section>

<section id="license"><div class="narrow">
  <h2>License</h2>
  <p>The code is MIT licensed (<a href="{REPO}/blob/main/LICENSE">LICENSE</a>). The screenshots and film frames on this
  site are from the project's own runs and recordings, and you may reuse them under the same license with credit to
  “Kris Garg, Video to 3D”.</p>
  <h2 style="margin-top:1.2em">Cite it</h2>
  <p>The <b>Cite this repository</b> button on <a href="{REPO}">GitHub</a> gives BibTeX and APA, generated from
  <code>CITATION.cff</code>.</p>
  <h2 style="margin-top:1.2em">Contribute</h2>
  <p>Bug reports, capture footage that breaks the pipeline, and pull requests are welcome: start with
  <a href="{REPO}/blob/main/CONTRIBUTING.md">CONTRIBUTING.md</a>. Security reports go through
  <a href="{REPO}/blob/main/SECURITY.md">SECURITY.md</a>.</p>
  <h2 style="margin-top:1.2em">Built on</h2>
  {ticks(['<a href="https://colmap.github.io/">COLMAP</a> (BSD-3-Clause)', '<a href="https://github.com/nerfstudio-project/gsplat">gsplat</a> (Apache-2.0)',
          '<a href="https://github.com/playcanvas/engine">PlayCanvas</a> and <a href="https://github.com/playcanvas/splat-transform">splat-transform</a> (MIT)',
          '<a href="https://nextjs.org/">Next.js</a>, <a href="https://react.dev/">React</a> and <a href="https://ffmpeg.org/">FFmpeg</a>',
          '<a href="https://vercel.com/font">Geist</a> typeface (SIL Open Font License 1.1)'])}
</div></section>
"""


def not_found():
    return f"""
<section class="page-head"><div class="narrow" style="text-align:center">
  <p class="eyebrow">404</p>
  <h1>That page is not here</h1>
  <p class="lede" style="margin-inline:auto">It may have moved. These are the places people usually want:</p>
  {cta(btn("/", "Home", "primary"), btn("/demo/", "Demo film"), btn("/install/", "Install"), btn("/faq/", "FAQ"))}
</div></section>
"""


# ---------------------------------------------------------------------------
# The page list. `card` is the share picture make_assets.py draws (1200x630).
# ---------------------------------------------------------------------------
def pages():
    p = [
        dict(path="/", title="Drone & Phone Video to Walkable 3D World · Open Source",
             desc="Open-source pipeline: one drone or phone video in, a walkable 3D Gaussian Splatting world out, with scale, a collision mesh and checks. Runs on a 6 GB GPU.",
             body=home(), kind="WebPage", image="poster", card_img="quiz-b",
             card_title="Turn one drone or phone video into a 3D world you can walk", card_sub="Open source · 3D Gaussian Splatting"),
        dict(path="/demo/", title="Demo (4:40): A 3D World Built from One Drone Video",
             desc="Watch a 12-second drone clip become a 3D world you can explore, measure, inspect, flood, plan on and walk, then see how the pipeline builds it.",
             body=demo(), kind="WebPage", image="poster", card_img="quiz-a", crumbs=[("Demo", "/demo/")],
             card_title="Real or rendered? A 3D world from one drone video", card_sub="Demo film · 4 min 40 s"),
        dict(path="/how-it-works/", title="How Video Becomes a Walkable 3D World: All 26 Steps",
             desc="From keyframes and the COLMAP camera solve to gsplat training, gravity and metric scale, a voxel collision mesh, a 14-check world gate and a headless walk test.",
             body=how_it_works(), kind="TechArticle", image="collider", card_img="collider", crumbs=[("How it works", "/how-it-works/")],
             card_title="How a video becomes a walkable 3D world", card_sub="COLMAP · gsplat · collision mesh · world gate"),
        dict(path="/results/", title="Measured Results: Drone & Phone 3D Scans on a 6 GB GPU",
             desc="Every number from a run's own logs: 72/72 cameras solved, 15,000 training steps in 13 min 38 s on an RTX 3050 6 GB, 65.4 m walked, 0 falls. Caveats included.",
             body=results(), kind="TechArticle", image="ab-labeled", card_img="explore", crumbs=[("Results", "/results/")],
             card_title="Measured, not promised: results from the run logs", card_sub="72/72 cameras · 13 min 38 s training · 0 falls"),
        dict(path="/real-or-rendered/", title="Real or Rendered? Spot the Gaussian Splatting Render",
             desc="Ten pairs from one drone clip: one half is a real video frame, the other a 3D Gaussian Splatting render from the same camera. Can you tell which is real?",
             body=quiz(), kind="WebPage", image="ab0", card_img="quiz-a", crumbs=[("Real or rendered?", "/real-or-rendered/")],
             card_title="Real or rendered? Take the ten-pair test", card_sub="Drone frames vs Gaussian Splatting renders"),
        dict(path="/ground-control-station/", title="Ground Control Station: Measure, Inspect & Plan on 3D Scans",
             desc="A console over the reconstruction with nine modes: explore, measure, inspect, operations, digital twin, plan, mission, place furniture and walk.",
             body=gcs(), kind="WebPage", image="measure", card_img="measure", crumbs=[("Ground Control Station", "/ground-control-station/")],
             card_title="Ground Control Station: nine modes on one scan", card_sub="Explore · Measure · Inspect · Plan · Mission · Walk"),
        dict(path="/applications/", title="Drone 3D Mapping Applications: Eight Ready Profiles",
             desc="Reconnaissance, urban planning, disaster assessment, construction, border mapping, inspection, archaeology and digital twins: one scan, eight profiles.",
             body=apps_hub(), kind="CollectionPage", image="operations", card_img="operations", crumbs=[("Applications", "/applications/")],
             card_title="One drone video, eight kinds of work", card_sub="Application profiles"),
    ]
    for a in APPS:
        p.append(dict(path=f"/applications/{a['slug']}/", title=a["title"], desc=a["desc"], body=app_page(a), kind="WebPage",
                      image=a["img"], card_img=a["img"], crumbs=[("Applications", "/applications/"), (a["short"], f"/applications/{a['slug']}/")],
                      card_title=a["name"] + " from drone video", card_sub="Application profile · --application " + a["id"]))
    p += [
        dict(path="/survey/", title="Survey Lane: LAS, GeoTIFF, OBJ, PLY, glTF & FBX from Drone Video",
             desc="Dense cloud, mesh and six georeferenced formats with CRS and vertical datum. Implemented and unit-tested; checkpoint accuracy not measured yet.",
             body=survey(), kind="TechArticle", image="heritage", card_img="heritage", crumbs=[("Survey lane", "/survey/")],
             card_title="Survey deliverables from drone video", card_sub="LAS · GeoTIFF · OBJ · PLY · glTF · FBX"),
        dict(path="/capture-guide/", title="How to Film Drone or Phone Video for 3D Reconstruction",
             desc="Arcs not pans, three heights, steady speed, locked exposure, 60–70% overlap, AR pose priors: how to shoot video COLMAP and Gaussian Splatting can solve.",
             body=capture_guide(), kind="TechArticle", image="explore", card_img="explore", crumbs=[("Capture guide", "/capture-guide/")],
             card_title="How to film video for 3D reconstruction", card_sub="Drone and phone capture guide"),
        dict(path="/install/", title="Install & Quick Start: Windows, NVIDIA GPU, Python, Node",
             desc="Clone, pull LFS, bootstrap two Python environments and run your first video. Commands, quality tiers, the console, tests and troubleshooting.",
             body=install(), kind="TechArticle", image="viewer", card_img="viewer", crumbs=[("Install", "/install/")],
             card_title="Install and run your first video", card_sub="Windows 10/11 · NVIDIA CUDA 12.4"),
        dict(path="/faq/", title="FAQ: Drone Video to 3D Model, Gaussian Splatting & VRAM",
             desc="Turning drone or phone video into a 3D model: GPU and VRAM, iPhone and Android, Linux, Unity and Unreal, scale, ground control points and alternatives.",
             body=faq(), kind="FAQPage", image="walk", card_img="walk", crumbs=[("FAQ", "/faq/")],
             card_title="Questions about video to 3D", card_sub="VRAM · phones · engines · scale"),
        dict(path="/about/", title="About Video to 3D and Its Author, Kris Garg",
             desc="Who builds this open-source drone-video-to-3D pipeline, how its numbers are kept honest, its license, how to cite it and what it is built on.",
             body=about(), kind="AboutPage", image="poster", card_img="plan", crumbs=[("About", "/about/")],
             card_title="About Video to 3D", card_sub="Open source · MIT · by Kris Garg"),
    ]
    for page in p:
        page.setdefault("crumbs", [])
        page.setdefault("updated", LAUNCH)
        page["card"] = "home" if page["path"] == "/" else page["path"].strip("/").replace("/", "-")
    return p
