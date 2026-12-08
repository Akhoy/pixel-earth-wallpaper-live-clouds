"""Build and publish one cloud mask for the latest complete 3-hour slot.

  1. slot = the latest 00/03/.../21Z scan at least ~1.5 h old (EUMETSAT and NOAA need that long to publish);
     if EUMETSAT does not have it yet, the slot before.
  2. the 5 satellite cloud masks for that slot (sat_masks.py) and EUMETSAT's IR mosaic, natural-colour visible and
     dust for the SAME slot (visir.py); x1.py builds the grey mask (v5 by day, matteason IR + dust elsewhere).
  3. 96 DDS tiles (6 cube faces x 4x4) + root.json, in the app's cloudMap format, into OUT/
     (+ the 6 faces as px..nz.jpg for ikirby's release 3).

Usage: python clouds/run.py --out site --base-url https://<owner>.github.io/<repo>"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import visir as V                                              # noqa: E402
import x1 as X1                                                # noqa: E402
from sat_masks import fetch_flags, MASK_SOURCES                # noqa: E402
from cubemap import equirect_to_cubemap, FACE_ORDER            # noqa: E402
from dxt1 import encode_tile_to_dds                            # noqa: E402
import debug                                                   # noqa: E402

W = 4096
FACE_SIZE, TILE_SIZE = 1024, 256
log = logging.getLogger("clouds")


def latest_slot(now: datetime) -> datetime:
    """Newest 3-hourly slot EUMETSAT has published for all three world layers (read from their WMS GetCapabilities),
    so a run picks a slot up as soon as it is out.  The satellite masks and cloud-top height for a slot are out ~20-30
    min after it, long before these layers.  If the capabilities cannot be read, assume a slot is out 1 h 30 after it."""
    import re
    import requests
    try:
        newest = []
        for layer in (V.LAYER_VISIBLE, V.LAYER_IR, V.LAYER_DUST):
            ws, name = layer.split(":")
            caps = requests.get(f"{V.WMS_URL.rsplit('/', 1)[0]}/{ws}/{name}/ows", timeout=30,
                                params=dict(service="WMS", version="1.3.0", request="GetCapabilities")).text
            newest.append(datetime.fromisoformat(re.search(r"/([0-9T:.\-]+)Z/PT3H", caps).group(1)).replace(tzinfo=timezone.utc))
        return min(newest)
    except Exception as exc:
        log.warning("EUMETSAT capabilities not readable (%r): guessing the latest slot from the clock", exc)
    t = now - timedelta(hours=1, minutes=30)
    return t.replace(hour=t.hour - t.hour % 3, minute=0, second=0, microsecond=0)


def seed_static_cache() -> None:
    """NASA's snapshot API (terrain proxy, monthly snow climatology) often does not answer GitHub's runners.  Seed
    visir's cache from the copies in assets/ so a failed fetch falls back to them instead of to 'no terrain/snow'.
    The snow fetch still runs first each month and wins when it succeeds."""
    V.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for src in (Path(__file__).parent.parent / "assets").glob("*.npz"):
        dst = V.CACHE_DIR / (src.stem + ".npy")
        if not dst.exists():
            np.save(dst, np.load(src)["a"])


def fetch_visir_layers(t: datetime) -> dict:
    iso = t.strftime("%Y-%m-%dT%H:%M:%S.000Z"); h = W // 2
    jobs = [(k, lay, bb) for k, lay in (("vis", V.LAYER_VISIBLE), ("ir", V.LAYER_IR), ("dust", V.LAYER_DUST))
            for bb in (V.BBOX_EAST, V.BBOX_WEST)]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: V._fetch_layer(j[1], j[2], h, iso), jobs))
    L = {k: V._stitch(res[2 * i], res[2 * i + 1]) for i, k in enumerate(("vis", "ir", "dust"))}
    if (L["ir"].max(-1) < 10).mean() > 0.5:                     # an unpublished scan comes back blank
        raise RuntimeError(f"EUMETSAT IR for {iso} is mostly empty")
    L["elev"] = V._fetch_elevation(W, h)
    L["snow"] = V._fetch_snow_ice_fraction(W, h)
    return L


def shade_of(gray: np.ndarray) -> np.ndarray:
    """(test repo, 2026-11-18 option 5) matteason's edge shading: cloud colour = 0.5 + 0.5 * blurred mask (3 px at
    4096), so thin edges and small cloud read grey and thick cores white.  Goes in the tiles' green channel; the
    patched earth.frag paints day cloud with it instead of pure white."""
    g = gaussian_filter(gray.astype(np.float32) / 255.0, 3.0 * gray.shape[1] / 4096, mode=("nearest", "wrap"))
    return ((0.5 + 0.5 * g) * 255).round().astype(np.uint8)


def write_tiles(gray: np.ndarray, dest: Path, jpg_only: bool = False) -> int:
    """R = B = cloud mask (alpha), G = shade_of(mask) (colour).
    (2026-12-05) Also px/nx/py/ny/pz/nz.jpg, the 6 whole faces ikirby's release 3 downloads (it reads only .r):
    the plain mask in all 3 channels, 4:4:4 so JPEG chroma subsampling can't blur it.
    jpg_only: skip the 96 DDS tiles (only the old app reads those).  Returns the number of files written."""
    dest.mkdir(parents=True, exist_ok=True)
    faces = equirect_to_cubemap(np.stack([gray, shade_of(gray), gray], -1), FACE_SIZE)
    n = 0
    for name, face in faces.items():
        Image.fromarray(np.repeat(face[..., :1], 3, -1)).save(dest / f"{name}.jpg", quality=92, subsampling=0)
        if jpg_only:
            n += 1; continue
        idx = FACE_ORDER.index(name)
        for row in range(FACE_SIZE // TILE_SIZE):
            for col in range(FACE_SIZE // TILE_SIZE):
                tile = face[row * TILE_SIZE:(row + 1) * TILE_SIZE, col * TILE_SIZE:(col + 1) * TILE_SIZE]
                (dest / f"{idx}_2_{col}_{row}.dds").write_bytes(encode_tile_to_dds(tile)); n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site")
    ap.add_argument("--base-url", required=True, help="site URL the --out folder is served from")
    ap.add_argument("--folder", default="", help="subfolder for versions/ (e.g. eu)")
    ap.add_argument("--root-name", default="root.json", help="name of the pointer file, e.g. root_eu.json")
    ap.add_argument("--jpg-only", action="store_true", help="write only the 6 JPG faces, no DDS tiles")
    ap.add_argument("--slot", help="YYYYmmddTHH (default: latest complete)")
    ap.add_argument("--skip-if-current", metavar="ROOT_JSON_URL",
                    help="exit without building when this published root.json already points at the latest slot "
                         "built with every satellite mask; if a mask was missing, rebuild and publish only if more "
                         "masks are available now")
    ap.add_argument("--raw", help="npz: load the fetched inputs from here if it exists, else save them there (local tuning)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    seed_static_cache()
    debug.record_urls()

    if a.raw and Path(a.raw).exists():
        R = np.load(a.raw, allow_pickle=True)
        t = datetime.fromisoformat(str(R["slot"])); L = {k: R[k] for k in ("vis", "ir", "dust", "elev", "snow", "cth") if k in R.files}
        per = R["per"].item(); used = list(per); flags = np.max(np.stack(list(per.values())), 0)
        clear = R["clear"] if "clear" in R.files else None
        cloud = R["cloud"] if "cloud" in R.files else None
        log.info("loaded inputs for %s from %s", t, a.raw)
        return finish(a, t, L, flags, used, per, clear, cloud)
    first = datetime.strptime(a.slot, "%Y%m%dT%H").replace(tzinfo=timezone.utc) if a.slot else latest_slot(datetime.now(timezone.utc))
    live_slot, live_masks = None, []        # slot and satellite masks of the live version
    if a.skip_if_current and not a.slot:
        import requests
        try:
            base = requests.get(a.skip_if_current, timeout=30).json()["baseUrl"]
            info = requests.get(base.rstrip("/") + "/_info.json", timeout=30).json()
            live_slot, live_masks = datetime.fromisoformat(info["slot"]), info.get("masks", [])
        except Exception:
            pass
        if live_slot == first and set(MASK_SOURCES) <= set(live_masks):
            log.info("published version already has slot %s with every mask: nothing to do", f"{first:%Y-%m-%d %HZ}"); return 0
        if live_slot == first:
            log.info("published version has slot %s but lacks %s: retrying those masks", f"{first:%Y-%m-%d %HZ}",
                     ", ".join(sorted(set(MASK_SOURCES) - set(live_masks))))
    for t in (first, first - timedelta(hours=3)):
        try:
            log.info("slot %s: fetching EUMETSAT IR / visible / dust ...", t.strftime("%Y-%m-%d %HZ"))
            L = fetch_visir_layers(t); break
        except Exception as exc:
            log.warning("slot %s not usable: %r", t.strftime("%HZ"), exc)
    else:
        log.error("no usable EUMETSAT slot"); return 1

    flags, used, per, clear, cloud = fetch_flags(t, W)
    log.info("satellite masks used: %s", ", ".join(used) or "none")
    if t == live_slot and len(used) <= len(live_masks):     # same slot as live (a retry, or the fallback slot)
        log.info("slot %s is live with as many masks (%d): not publishing", f"{t:%HZ}", len(live_masks)); return 0
    try:                                    # (X28) EUMETSAT cloud-top height: confirms cloud for the cold-region boost
        import cth
        L["cth"] = cth.fetch_height(t)
    except Exception as exc:                # no height -> no cold-region boost, the rest is unchanged
        log.warning("cloud-top height not available: %r", exc)
    if a.raw:
        np.savez(a.raw, slot=t.isoformat(), per=np.array(per, dtype=object), clear=clear, cloud=cloud, **L)
    return finish(a, t, L, flags, used, per, clear, cloud)


def finish(a, t, L, flags, used, per, clear=None, cloud=None) -> int:
    # (2026-11-28) X28 look: pure visible by day + matteason IR/dust elsewhere (x1.py).  per/clear/cloud stay Americas-first.
    if clear is None or cloud is None:
        raise RuntimeError("X1 needs the satellites' clear/cloud verdicts (re-fetch the raw inputs)")
    sources = {}
    mask = X1.compute_mask(t, L, per, clear, cloud, sources)     # Americas-first, as the tiles expect

    # Build time to the second, like the NASA feed (versions/20261205T131245Z/): every build (incl. a rebuild of the
    # same slot) gets a new baseUrl and the phone downloads it.  The slot is in _info.json.
    out = Path(a.out); vid = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}Z"
    sub = f"{a.folder}/versions" if a.folder else "versions"
    vdir = out / sub / vid
    n = write_tiles(mask, vdir, jpg_only=a.jpg_only)
    nodata = X1.nasa_nodata(t)                                   # debug images on NASA's grid and coverage
    Image.fromarray(np.where(nodata, 0, mask).astype(np.uint8)).save(vdir / "_debug_cloud_mask.png")
    debug.land_debug(mask).save(vdir / "_debug_cloud_mask_land.png")
    X1.source_map(sources, t, nodata).save(vdir / "_debug_sources.jpg", quality=92)
    try:                                                         # (2026-11-28) colour check image
        debug.color_preview(mask, V.CACHE_DIR).save(vdir / "_preview_color.jpg", quality=88)
    except Exception as exc:
        log.warning("colour preview failed: %r", exc)
    debug.write_urls(vdir / "_sources.txt")
    (vdir / "_info.json").write_text(json.dumps({"slot": t.isoformat(), "built": datetime.now(timezone.utc).isoformat(),
                                                 "masks": used, "mean": round(float(mask.mean()) / 255, 4)}, indent=1))
    (out / a.root_name).write_text(json.dumps({"baseUrl": f"{a.base_url.rstrip('/')}/{sub}/{vid}/"}))
    log.info("wrote %d tile files -> %s; %s -> %s", n, vdir, a.root_name, vid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
