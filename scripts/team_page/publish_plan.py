"""The built page's files in groups small enough for one artifact publish each (64 MB, 255 files),
with the media type each needs:

    python scripts/team_page/publish_plan.py runs/artifact_cmp/site_v2 [--since runs/artifact_cmp/site]

Prints one JSON ``files`` map per group (sources relative to the site folder); the page itself
(``index.html``) is the publish's ``file_path``. ``_preview.html`` (shots.py) is left out. With
``--since`` (the folder of the version already published), only files that are new or whose bytes
changed are listed: an update to the same artifact keeps the files it leaves out. Files of the old
folder that the new build no longer has are printed to stderr (publish them as ``null`` to remove them).
"""
import argparse
import json
import sys
from pathlib import Path

LIMIT = 60e6
TYPES = {".txt": "text/plain", ".js": "text/javascript", ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png"}
SKIP = ("index.html", "_preview.html")

ap = argparse.ArgumentParser()
ap.add_argument("site")
ap.add_argument("--since")
a = ap.parse_args()
site = Path(a.site)
files = sorted(p for p in site.rglob("*") if p.is_file() and p.name not in SKIP)
if a.since:
    old = Path(a.since)
    same = lambda p: (old / p.relative_to(site)).is_file() and (old / p.relative_to(site)).read_bytes() == p.read_bytes()  # noqa: E731
    kept = [p for p in files if same(p)]
    files = [p for p in files if not same(p)]
    gone = sorted(str(q.relative_to(old)) for q in old.rglob("*") if q.is_file() and q.name not in SKIP and not (site / q.relative_to(old)).exists())
    print(f"# {len(kept)} files unchanged since {old}; {len(gone)} no longer built: {gone}", file=sys.stderr)
# the page's code and index first, then one example at a time
key = lambda p: (0 if p.parts[len(site.parts)] == "js" or p.name == "examples.json" else 1, str(p))  # noqa: E731
groups, cur, size = [], {}, 0.0
for p in sorted(files, key=key):
    rel = str(p.relative_to(site))
    b = p.stat().st_size
    if cur and (size + b > LIMIT or len(cur) >= 250):
        groups.append(cur)
        cur, size = {}, 0.0
    cur[rel] = {"from": rel, "contentType": TYPES[p.suffix]}
    size += b
if cur:
    groups.append(cur)
for i, g in enumerate(groups):
    mb = sum((site / k).stat().st_size for k in g) / 1e6
    print(f"# group {i + 1}: {len(g)} files, {mb:.1f} MB", file=sys.stderr)
print(json.dumps(groups))
