# Live clouds and lightning for the Pixel "Earth" wallpaper (EUMETSAT version)

The Pixel "Earth" live wallpaper used to show real clouds and lightning, downloaded from Google. Google turned
that service off. This branch rebuilds both from public weather-satellite pictures and puts the result where the
wallpaper app can download it.

There are two cloud versions of the app:

| App | Clouds come from | Updated | Lightning |
|---|---|---|---|
| `earth-live-clouds-v2.0.0-nasa.apk` | NASA's daily satellite photos (the `main` branch) | about once a day | this branch |
| `earth-live-clouds-v2.0.0-eumetsat.apk` | weather satellites, built here | every 3 hours | this branch |

Both install as an update over the earlier version of the app. Only one can be installed at a time; installing
the other one replaces it.

## What you see on the phone
- **Clouds** are where weather satellites saw cloud a few hours ago. By day they follow the satellites' real
  colour photos. At night they come from heat (infrared) pictures, since cold cloud tops show up even in the dark.
- **Lightning** flashes are drawn where lightning struck in the last 15 minutes or so. The list is refreshed every
  hour.
- The phone checks for new clouds at most every 2 hours, when the wallpaper comes back on screen. So clouds on the
  phone are usually 3 to 6 hours old.
- The EUMETSAT app also has a settings screen. Open it from the wallpaper picker's **Settings**. It can:
  - pin the globe to a place you choose;
  - choose the morning, afternoon or evening view, or leave it to follow the clock;
  - fix the time of day;
  - show which cloud update is on screen, and fetch the newest one;
  - open **Spin the Earth**, where you can turn the globe with a finger.

## Where the pictures come from
- **EUMETSAT**, the European weather-satellite agency, puts together world pictures from several geostationary
  weather satellites every 3 hours. It provides a natural-colour daytime photo, an infrared picture, a dust
  picture and cloud-top heights.
- **Cloud masks** from five satellites decide where thin cloud goes, by marking each spot as "cloud" or "clear":
  Meteosat (2 satellites over Europe/Africa and the Indian Ocean), GOES-East, GOES-West (the Americas) and
  Himawari (Asia/Pacific).
- **Lightning** comes from Xweather's lightning map. If that is not available, it comes from the lightning cameras
  on the GOES and Meteosat satellites. The fallback covers the Americas, Europe and Africa, but not Asia or
  Australia.
- NASA's world photos are only used to check that the result looks right. They are not part of the picture.

## How it runs
Everything runs on GitHub's free build machines (GitHub Actions); nothing runs on the phone except the download.

1. **Clouds, every 3 hours** (`.github/workflows/clouds.yml`): about 10 minutes after EUMETSAT publishes a new
   world picture, a build downloads the satellite pictures and turns them into one grey cloud map. It saves the
   map as the six square faces of a cube (the shape the wallpaper wraps around the globe), then publishes it here.
   A build takes about 6 minutes. If the newest picture is already published, the build stops early.
2. **Lightning, every hour** (`.github/workflows/storms.yml`): downloads the latest strikes and publishes the list.
3. The builds are started by [cron-job.org](https://cron-job.org), a free scheduling service. GitHub's own
   timer only works on the repository's main branch.

## What gets published (on this branch)
The app downloads these through `https://raw.githubusercontent.com/Akhoy/pixel-earth-wallpaper-live-clouds/eumetsat/...`.

- `root.json`: tells the app which cloud update is the newest one, for example
  `{"baseUrl": ".../versions/20261206T131245Z/"}`. The folder name is the time the update was built (UTC).
- `versions/<time>/`: the cloud map. `px.jpg` ... `nz.jpg` are the six cube faces the app downloads. The `.dds`
  files are the same map in the older app's format. Files starting with `_` are for checking by eye:
  - `_preview_color.jpg`: the clouds laid over a world photo;
  - `_debug_cloud_mask.png`: the bare cloud map;
  - `_debug_sources.jpg`: which satellite each cloud came from;
  - `_info.json`: which satellite picture (slot) it was built from;
  - `_sources.txt`: every address that was downloaded.
- `storm_locations`, `storm_locations.compressed`: lightning positions in the app's format.
- `storms.json`, `storms_preview.png`: the same positions, readable and on a map.

Only the newest cloud update is kept. All published files sit in one commit at the top of this branch, titled
`data: ...`. Each build replaces that commit, so the branch does not grow by about 10 MB every 3 hours.

## For maintainers
- Code: `clouds/run.py` builds the cloud map. The look is set in `clouds/x1.py` ("X28", approved 2026-11-28).
  `clouds/storms.py` builds the lightning list. `clouds/publish_branch.sh` publishes to this branch.
- Pushing a code change to this branch starts a fresh build of the files you changed. The bot's own `data:`
  commits do not start builds.
- When you commit code, the published files are already in your copy (from the `data:` commit). Commit only
  code, for example `git add clouds/`. The next build moves the data commit back to the top.
- Secrets: `XWEATHER_CLIENT_ID` and `XWEATHER_CLIENT_SECRET` (repository settings, Secrets and variables,
  Actions). Without them, lightning uses the satellite fallback.
- Start a build by hand: `gh workflow run clouds.yml --ref eumetsat` (or `storms.yml`).
- cron-job.org jobs: POST to
  `https://api.github.com/repos/Akhoy/pixel-earth-wallpaper-live-clouds/actions/workflows/clouds.yml/dispatches`
  with body `{"ref": "eumetsat"}` and a GitHub token that may run workflows.
  - Clouds: at 02:50, 05:50, ... 23:50 UTC, plus a retry at 00:15, 03:15, ... 21:15.
  - Storms: at minute 17 of every hour, using `storms.yml` in place of `clouds.yml`.
- Run locally:
  ```
  pip install -r requirements.txt
  python clouds/run.py --out site --base-url http://localhost:8765 [--slot YYYYmmddTHH]
  ```
  The first run downloads one full Himawari file (~350 MB) to cache its fixed lat/lon grid in `cache/`.
- The previous contents of this branch are kept as `old-eumetsat` in
  [Akhoy/test-earth-clouds](https://github.com/Akhoy/test-earth-clouds/tree/old-eumetsat).
