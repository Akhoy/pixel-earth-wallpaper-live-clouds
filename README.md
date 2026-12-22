# pixel-earth-wallpaper-live-clouds

Live clouds and lightning for the Pixel "Earth" live wallpaper (Google's Marvelous Marble, `com.breel.wallpapers18`).
Google's own cloud and storm feeds stopped updating in April 2026. Although Google's feed has started updating again after a long gap, this project remains relevant because it provides more detailed cloud imagery than Google and eliminates the app's dependency on Google to keep its feed updated.

## Download

Get the app from the [latest release](../../releases/latest). There are two versions; install one.

| | **NASA: detailed, daily** | **EU: fresh, every 3 hours** |
|---|---|---|
| Clouds | Sharp, detailed | Softer, less detail |
| Updated | Once a day (yesterday's clouds) | Every 3 hours (today's weather) |
| Source | NASA satellite photos | EUMETSAT and other weather satellites |

Both show live lightning storms, updated hourly. Install notes are on the release page.

## How it works

Three GitHub Actions workflows build the data and publish it to GitHub Pages
(`https://akhoy.github.io/pixel-earth-wallpaper-live-clouds/`). [cron-job.org](https://cron-job.org) starts them.

| Workflow | What it does | When (UTC) |
|---|---|---|
| [NASA clouds](.github/workflows/nasa-clouds.yml) | Turns yesterday's NASA VIIRS photos (NOAA-20, NOAA-21) into a cloud map | 04:30, 05:30, 06:30 |
| [EU clouds](.github/workflows/clouds.yml) | Builds a cloud map from EUMETSAT's 3-hourly world images and the Meteosat, GOES and Himawari cloud masks | Every 15 min, 1–3 h after each 3-hourly slot |
| [Lightning storms](.github/workflows/storms.yml) | Lightning from [Xweather](https://www.xweather.com) (NOAA GLM and EUMETSAT as fallback) | Hourly at :17 |

What the app downloads:

```
root.json        -> nasa/versions/<time>/   NASA clouds (6 JPG faces + 96 DDS tiles for v1.0.0)
root_eu.json     -> eu/versions/<time>/     EU clouds (6 JPG faces)
storm_locations, storm_locations.compressed lightning
```

## Repo layout

- `pipeline/` — NASA clouds (`run_pipeline.py`)
- `clouds/` — EU clouds (`run.py`) and lightning (`storms.py`)
- `scripts/publish_pages.sh` — publishes one workflow's files to GitHub Pages without touching the others'
- `tests/` — tests for the NASA polar fill

## Run locally

```bash
pip install -r requirements.txt
python pipeline/run_pipeline.py --width 4096 --out site --folder nasa      # NASA clouds
python clouds/run.py --out site --folder eu --root-name root_eu.json --jpg-only --base-url http://localhost:8000
python clouds/storms.py --out site                                          # needs XWEATHER_CLIENT_ID / _SECRET
```

## Credits

- App: Google (original). Improved release of the Pixel wallpaper by [ikirby](https://github.com/iKirby).
- Cloud and lightning feeds: [Akhoy](https://github.com/Akhoy).
- EU clouds use the thin-cloud method from [live-cloud-maps](https://github.com/matteason/live-cloud-maps) by
  [Matt Eason](https://github.com/matteason) (CC0).

## Data sources and attribution

- **NASA clouds:** We acknowledge the use of imagery provided by services from NASA's Global Imagery Browse Services
  ([GIBS](https://www.earthdata.nasa.gov/gibs)), part of NASA's Earth Science Data and Information System (ESDIS).
  VIIRS true-colour imagery from NOAA-20 and NOAA-21; NASA Blue Marble Next Generation for cloud-free ground.
- **EU clouds:** Contains modified EUMETSAT Meteosat data and products 2026 ([EUMETSAT](https://www.eumetsat.int)).
  Also uses NOAA GOES-18/19 cloud masks and JMA Himawari-9 cloud masks (produced by JMA, distributed by NOAA), from the
  [NOAA Open Data Dissemination](https://www.noaa.gov/information-technology/open-data-dissemination) program, and NASA
  GIBS snow and elevation layers.
- **Lightning:** <a href="https://www.xweather.com/" target="_blank" title="Powered by Vaisala Xweather">Powered by Vaisala Xweather</a>
  - If Xweather is unavailable: NOAA GOES-18/19 GLM lightning and the EUMETSAT Meteosat Third Generation Lightning Imager.

The images published here are modified from the original data. This project is unofficial and not endorsed by, or
affiliated with, Google, NASA, NOAA, EUMETSAT, JMA or Vaisala Xweather. All rights to the original app remain with
Google.
