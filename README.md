# pixel-earth-wallpaper-live-clouds

A data pipeline that fetches real satellite cloud imagery daily and publishes
it as a cloud-density mask, in the exact cube-face tile format that Google's
"Marvelous Marble" Earth live wallpaper (`com.breel.wallpapers18`, a Pixel
wallpaper) expects. The app's own two live-data endpoints (cloud tiles and
lightning-storm locations) both stopped updating years ago; this project
replaces the cloud-tile side with real, current data.

**This repo contains the pipeline only — no Google code or assets are in the
source tree.** The app side is a patched build of Google's original wallpaper
APK (its `CloudsProvider` repointed at the URL this pipeline publishes to). That
patched APK is **not** part of the source; it is attached as a binary on the
[Releases page](../../releases) — see [Download the patched app](#download-the-patched-app).

## How it works

The site has two cloud feeds and one storm feed, each built by its own
GitHub Actions workflow (see [What gets published](#what-gets-published)).
This section describes the NASA feed.

Once a day, [GitHub Actions](.github/workflows/nasa-clouds.yml) runs
[`pipeline/run_pipeline.py`](pipeline/run_pipeline.py), which:

1. **Fetches** the latest full-Earth true-color mosaic from three
   independent polar-orbiting satellites — NOAA-20, NOAA-21, and Suomi
   NPP (VIIRS instrument), via NASA's public GIBS API (`pipeline/gibs.py`).
   Three sources are used because any single satellite's daily mosaic has
   real defects: granule-to-granule stitching seams, transient haze/smoke,
   and sun-glint.
2. **Derives a grayscale cloud-density mask from each satellite
   independently** (`pipeline/cloud_mask.py`) — clouds are bright *and*
   low-saturation (white/gray), while land and ocean are comparatively
   colorful, so `brightness × (1 − saturation)` (with a tuned gamma curve)
   gives a per-pixel "how cloud-like is this" score.
3. **Combines the three masks via a per-pixel median**
   (`pipeline/merge.py`). This is deliberately done *after* deriving each
   mask, not before combining the raw photos — combining photos first
   (e.g. always picking the darkest/clearest reading) also discards real,
   fast-evolving convective cloud whenever only one of the three
   ~30–100-minute-apart passes caught it. Taking the median of independently
   derived masks keeps that cloud while still rejecting genuine
   single-satellite outliers (glint, a stitching seam).
4. **Fills any remaining gaps** (missing swaths, polar night) from the
   previous run's cache, then inpaints anything still missing, and cleans
   up the Antarctic coverage edge specifically (`fix_antarctic_cap`).
5. **Reprojects** the equirectangular mask onto 6 cube faces in the same
   sampling convention the app's shader uses (`pipeline/cubemap.py`), and
   **encodes** each face into 256×256 DXT1/DDS tiles with a hand-written
   encoder verified byte-for-byte against the app's original tile format
   (`pipeline/dxt1.py`).
6. **Publishes** the tiles (plus the same 6 faces as JPGs for the
   release-3 app) and a `root.json` pointer file. `root.json` lives at a
   stable URL; its `baseUrl` field points at a fresh
   `nasa/versions/<timestamp>/` folder each run, so the app's own "has the
   baseUrl changed?" check correctly notices new data is available.

## What gets published

GitHub Pages serves the repo's `gh-pages` branch at
`https://akhoy.github.io/pixel-earth-wallpaper-live-clouds/`:

```
root.json          -> nasa/versions/<build time>/   NASA clouds, once a day
nasa/versions/<t>/    96 DDS tiles (older app) + px/nx/py/ny/pz/nz.jpg (release 3)
root_eu.json       -> eu/versions/<build time>/     EU clouds, every 3 hours
eu/versions/<t>/      px/nx/py/ny/pz/nz.jpg only
storm_locations, storm_locations.compressed         lightning storms, hourly
```

| Workflow | Builds | Trigger |
|---|---|---|
| [NASA clouds](.github/workflows/nasa-clouds.yml) | `root.json` + `nasa/` | cron-job.org calls it at 04:30 / 05:30 / 06:30 UTC |
| [EU clouds](.github/workflows/clouds.yml) | `root_eu.json` + `eu/` | cron-job.org calls it every 3 hours |
| [Lightning storms](.github/workflows/storms.yml) | `storm_locations*`, `storms.json` | cron-job.org calls it hourly at :17 UTC |

Each workflow replaces only its own files on `gh-pages`
(`scripts/publish_pages.sh`), so the three never overwrite each other.
`gh-pages` is kept as a single commit so the branch does not grow.

## Download the patched app

A ready-to-install, working APK is attached to the latest
[release](../../releases/latest). It is Google's original "Marvelous Marble"
Earth wallpaper (`com.breel.wallpapers18`) with two small patches:

- `CloudsProvider` fetches its cloud tiles from this project's GitHub Pages
  URL (above) instead of Google's dead endpoint.
- `targetSdkVersion` is raised from 31 to 35 so current Android versions
  (tested on Android 17) don't flag it as built for an older version.

Everything else — shaders, textures, day/night maps — is Google's stock app,
unmodified (the storms feed keeps Google's original, now-dead URL). The lightning-storm feed is **not** replaced yet (see
[Status](#status--known-limitations)).

**Install:** download the `.apk` from the release, open it on your Android
device and allow "install unknown apps" when prompted, then choose the
wallpaper from Wallpaper & style → live wallpapers. The app has no launcher
icon (same as Google's original); it only appears in the wallpaper picker. The APK is signed with a
debug key, so it will not update an official Google build in place — uninstall
that copy first if one is installed.

**Note:** this is an unofficial, unaffiliated modification of Google's app,
shared for preservation and personal use. All rights to the original app and
its assets remain with Google.

## Polar holes and the date line

VIIRS true-color needs daylight, so each pole is blank for part of the year (the app draws that side of the
Earth dark anyway), and the daily mosaic's two edges (the date line) were photographed ~24h apart.

`pipeline/polar.py` measures each pole's hole from that day's data and fills it with the surrounding clouds'
brightness plus the fine texture of a **fixed** real-cloud photo (`pipeline/assets/polar_texture.png`, baked by
`scripts/make_polar_texture.py`). Nothing is fetched and nothing needs tuning from day to day. The polar step only
ever changes the two polar faces and can never stop an update. If the fill itself crashes for a pole, that pole
reuses the previously published polar tiles (read from the site before the new version replaces them), and only if
those are unavailable too is it published as built (the other four faces always are). `merge.soften_dateline` cross-fades the date-line seam. Each run writes
`_debug_polar_report.json` saying what ran; `--no-polar` skips it.

(An earlier version filled the Arctic from thermal infrared with tuned quality limits; each new season or data
outage broke a rule, so it was replaced by the fixed-texture design above.)

Tests: `python -m unittest discover -s tests`. Needs `scipy` (in requirements.txt).

## Repo layout

- `pipeline/run_pipeline.py` — the daily NASA cloud-mask job (entry point run by CI)
- `clouds/run.py` — the 3-hourly EU cloud-mask job (EUMETSAT world mosaic +
  satellite cloud masks); `clouds/storms.py` — the hourly storm job
- `scripts/publish_pages.sh` — publishes one workflow's files to `gh-pages`
- `pipeline/gibs.py` — fetches VIIRS true-color mosaics from NASA GIBS
- `pipeline/cloud_mask.py` — per-satellite cloud-density derivation
- `pipeline/merge.py` — median-of-masks combining, cache gap-fill, inpainting
- `pipeline/cubemap.py` — equirectangular → 6-cube-face reprojection
- `pipeline/dxt1.py` — hand-written DXT1/DDS tile encoder
- `pipeline/serve.py` — small local dev server (rewrites `root.json`'s
  `baseUrl` to match whatever host it's reached on — used only for local
  testing; production serving is GitHub Pages)
- `pipeline/preview_globe.py` — renders a candidate cloud mask through the
  same day/night/terminator/atmosphere shader math the app uses, so changes
  can be judged without a phone
- `pipeline/clearsky.py` — an experimental multi-day clear-sky reference
  builder (evaluated, not currently wired into the production mask — see
  inline docstrings for why)
- `pipeline/storms.py`, `run_storms.py`, `run_storms_pipeline.py`,
  `storm_protobuf.py`, `glm_lightning.py`, `geos_reproject.py` — a separate,
  currently **deprioritized** pipeline for replacing the app's frozen
  lightning-storm feed. Superseded by `clouds/storms.py`.
- `realtime_geo/` — an earlier, abandoned experiment overlaying live INSAT/
  GOES/EUMETSAT geostationary imagery instead of polar-orbiting VIIRS (kept
  for reference; see `realtime_geo/README.md`)

## Running locally

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Build one day's cloud mask into output/latest/ (add --folder nasa for the site layout)
python3 pipeline/run_pipeline.py --width 4096 --out output/latest

# Serve it locally (rewrites baseUrl to whatever host/IP it's reached on)
python3 pipeline/serve.py --port 8765 --dir output/latest
```

## Status / known limitations

- **Storms/lightning**: not yet part of the scheduled cloud-only pipeline
  above. The app's `StormsProvider` still points at a local dev server, not
  a public host — revisiting this is a separate, later task.
- **Cache continuity in CI**: each GitHub Actions run starts from a clean
  checkout, so the "fill gaps from yesterday's cache" step has nothing to
  fall back on between scheduled runs (falls straight through to
  inpainting instead). Works fine in practice — VIIRS coverage is normally
  well above the pipeline's minimum-coverage floor — but isn't as robust as
  a long-running server with a persistent cache would be.
