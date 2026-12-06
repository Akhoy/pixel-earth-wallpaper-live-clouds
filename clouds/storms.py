"""Build the app's `storm_locations` protobuf (what StormsProvider downloads) from live lightning maps.

Primary: Xweather `lightning-strikes-15m` map tiles for the whole Earth (zoom 2, rows y=1..2 = lat +-66 deg, 8 tiles;
         hourly that's ~5,800 of the free tier's 15,000 accesses a month).
Fallback (Xweather key missing, error, quota or revoked): NOAA GOES-19/18 GLM flashes (Americas/Pacific/Atlantic)
         + EUMETSAT MTG Lightning Imager `mtg_fd:li_afa` WMS raster (Europe/Africa/Atlantic). No Asia/Australia then.

Every lit map pixel becomes a point (so storm areas keep their shape, not one point per blob); points are then
merged on a ~1 deg grid.  Writes <out>/storm_locations, storm_locations.compressed (zlib, CompressionUtils.decompress),
storms.json and storms_preview.png.  Key from env XWEATHER_CLIENT_ID / XWEATHER_CLIENT_SECRET; never printed.

    python clouds/storms.py --out site [--fallback]      (key: repo secrets, see .github/workflows/storms.yml)
"""
import argparse, io, json, math, os, re, struct, sys, zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scipy import ndimage

TILE = 256
XW_LAYER = "lightning-strikes-15m"
XW_ZOOM, XW_ROWS = 2, (1, 2)            # z2 rows 1..2 span lat +66.5 .. -66.5
CELL_DEG = 1.0                          # merge grid (~110 km)
GLM_MINUTES = 15                        # match Xweather's 15-minute window


# ---------- Xweather (primary)
def xweather_points(cid: str, secret: str) -> np.ndarray:
    n = 2 ** XW_ZOOM
    mosaic = np.zeros((TILE * len(XW_ROWS), TILE * n), bool)

    def tile(xy):
        x, y = xy
        url = f"https://maps.api.xweather.com/{cid}_{secret}/{XW_LAYER}/{XW_ZOOM}/{x}/{y}/current.png"
        try:
            r = requests.get(url, timeout=40)
        except requests.RequestException as e:          # message would contain the key: report type only
            raise RuntimeError(f"xweather tile {x},{y}: {type(e).__name__}") from None
        if r.status_code != 200 or not r.content.startswith(b"\x89PNG"):
            raise RuntimeError(f"xweather tile {x},{y}: http {r.status_code} {r.content[:120]!r}")
        return x, y, np.array(Image.open(io.BytesIO(r.content)).convert("RGBA"))[..., 3] > 128

    with ThreadPoolExecutor(8) as ex:
        for x, y, m in ex.map(tile, [(x, y) for y in XW_ROWS for x in range(n)]):
            r0 = (y - XW_ROWS[0]) * TILE
            mosaic[r0:r0 + TILE, x * TILE:(x + 1) * TILE] = m
    # each strike is drawn as a ~6 px dot: shrink dots back toward their centres, keep lone dots as 1 px
    core = ndimage.binary_erosion(mosaic, iterations=2)
    lab, k = ndimage.label(mosaic)
    lone = np.setdiff1d(np.arange(1, k + 1), np.unique(lab[core]))
    if len(lone):
        core[tuple(np.round(np.array(ndimage.center_of_mass(mosaic, lab, lone))).astype(int).T)] = True
    py, px = np.nonzero(core)
    world = TILE * n
    lon = (px + 0.5) / world * 360 - 180
    merc_y = (py + 0.5 + XW_ROWS[0] * TILE) / world
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * merc_y))))
    return np.stack([lat, lon], 1)


# ---------- GOES GLM (fallback)
def glm_points(minutes: int = GLM_MINUTES) -> np.ndarray:
    import h5py
    now = datetime.now(timezone.utc)
    pts = []
    for bucket in ("noaa-goes19", "noaa-goes18"):
        keys = []
        for h in sorted({(now - timedelta(minutes=m)).replace(minute=0, second=0, microsecond=0) for m in (0, minutes)}):
            prefix = f"GLM-L2-LCFA/{h.year}/{h.timetuple().tm_yday:03d}/{h.hour:02d}/"
            xml = requests.get(f"https://{bucket}.s3.amazonaws.com/", params={"list-type": "2", "prefix": prefix},
                               timeout=30).text
            keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        # file names carry the scan start: ..._sYYYYJJJHHMMSSs_...
        cutoff = (now - timedelta(minutes=minutes)).strftime("%Y%j%H%M%S")
        keys = [k for k in keys if (m := re.search(r"_s(\d{13})", k)) and m.group(1) >= cutoff]

        def fetch(key):
            r = requests.get(f"https://{bucket}.s3.amazonaws.com/{key}", timeout=60)
            r.raise_for_status()
            return r.content

        got = []
        with ThreadPoolExecutor(8) as ex:              # download in parallel; HDF5 parsing is not thread-safe
            for b in ex.map(fetch, keys):
                with h5py.File(io.BytesIO(b), "r") as f:   # GLM L2 netCDF4 = HDF5
                    ok = f["flash_quality_flag"][:] == 0
                    p = np.stack([f["flash_lat"][:][ok], f["flash_lon"][:][ok]], 1).astype(np.float64)
                if len(p):
                    got.append(p)
        print(f"  {bucket}: {len(keys)} files, {sum(map(len, got))} flashes")
        pts += got
    return np.concatenate(pts) if pts else np.empty((0, 2))


# ---------- MTG Lightning Imager (fallback)
def mtg_points() -> np.ndarray:
    bbox, size = (-70, -70, 70, 70), 1400            # = the layer's advertised extent
    # A GetMap without TIME does not return the latest step (points landed on clear ground), so ask for the
    # newest time from the layer's capabilities and union the last 3 five-minute steps (~15 min, like Xweather).
    caps = requests.get("https://view.eumetsat.int/geoserver/mtg_fd/li_afa/ows", timeout=60, params={
        "service": "WMS", "version": "1.3.0", "request": "GetCapabilities"}).text
    latest = datetime.strptime(re.search(r'<Dimension name="time" default="([^"]+)"', caps).group(1),
                               "%Y-%m-%dT%H:%M:%SZ")
    mask = np.zeros((size, size), bool)
    for k in range(3):
        r = requests.get("https://view.eumetsat.int/geoserver/wms", timeout=60, params={
            "service": "WMS", "version": "1.1.1", "request": "GetMap", "layers": "mtg_fd:li_afa", "srs": "EPSG:4326",
            "bbox": ",".join(map(str, bbox)), "width": size, "height": size, "format": "image/png",
            "transparent": "true", "time": (latest - timedelta(minutes=5 * k)).strftime("%Y-%m-%dT%H:%M:%SZ")})
        r.raise_for_status()
        # opaque pixels only: the faint anti-aliased halo is near-transparent white (the old `L > 40` test counted it)
        mask |= np.array(Image.open(io.BytesIO(r.content)).convert("RGBA"))[..., 3] > 128
    py, px = np.nonzero(mask)
    lon = bbox[0] + (px + 0.5) / size * (bbox[2] - bbox[0])
    lat = bbox[3] - (py + 0.5) / size * (bbox[3] - bbox[1])
    return np.stack([lat, lon], 1)


# ---------- merge + encode
def merge(points: np.ndarray) -> np.ndarray:
    if not len(points):
        return points
    keys = np.floor(points / CELL_DEG).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = np.zeros((inv.max() + 1, 2))
    np.add.at(out, inv, points)
    return out / np.bincount(inv)[:, None]


def encode(points: np.ndarray) -> bytes:
    """StormLocations { repeated LatLng locations = 1; }  LatLng { float lat_deg = 1; float lng_deg = 2; }"""
    entry = lambda la, lo: b"\x0d" + struct.pack("<f", la) + b"\x15" + struct.pack("<f", lo)  # noqa: E731
    return b"".join(b"\x0a\x0a" + entry(float(la), float(lo)) for la, lo in points)


def preview(points: np.ndarray, path: Path):
    w, h = 1440, 720
    img = np.full((h, w, 3), 24, np.uint8)
    img[::60], img[:, ::60] = 50, 50
    for la, lo in points:
        y, x = int((90 - la) / 180 * h), int((lo + 180) / 360 * w)
        img[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = (255, 230, 60)
    Image.fromarray(img).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fallback", action="store_true", help="skip Xweather (test the GOES + Meteosat path)")
    a = ap.parse_args()
    cid, secret = os.environ.get("XWEATHER_CLIENT_ID"), os.environ.get("XWEATHER_CLIENT_SECRET")

    raw, source = None, None
    if cid and secret and not a.fallback:
        try:
            raw, source = xweather_points(cid, secret), "xweather"
        except Exception as e:
            print("Xweather failed, using fallback:", e)
    elif not a.fallback:
        print("No Xweather key, using fallback")
    if raw is None:
        parts, names = [], []
        for name, fn in (("goes-glm", glm_points), ("mtg-li", mtg_points)):
            try:
                p = fn(); parts.append(p); names.append(name); print(f"  {name}: {len(p)} raw points")
            except Exception as e:
                print(f"  {name} failed: {type(e).__name__}: {e}")
        if not parts:
            sys.exit("all lightning sources failed; leaving previous storm_locations in place")
        raw, source = np.concatenate(parts), "+".join(names)

    pts = merge(raw)
    pb = encode(pts)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "storm_locations").write_bytes(pb)
    (a.out / "storm_locations.compressed").write_bytes(zlib.compress(pb, 9))
    (a.out / "storms.json").write_text(json.dumps({
        "source": source, "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "count": len(pts), "points": np.round(pts, 2).tolist()}))
    preview(pts, a.out / "storms_preview.png")
    print(f"{source}: {len(raw)} raw -> {len(pts)} storm points, {len(pb)} B -> {a.out}")


if __name__ == "__main__":
    main()
