"""Build pipeline/assets/clear_ground_4096x2048.npz: how bright each patch of LAND looks with no cloud on it,
measured with the same "bright and unsaturated" score cloud_mask.rgb_to_cloud_mask uses.

Without it, bright bare ground (Sahara, Arabia, Australia's interior, Central Asia) scores 0.3-0.45 as "cloud" every
day and draws as a grey-white veil over the continents.  rgb_to_cloud_mask subtracts this level on land.

Source: NASA Blue Marble Next Generation (cloud-free), from NASA GIBS WMS, at the pipeline's 4096x2048 equirect grid.
Land/sea: assets/sea_mask_4096x2048.npz (1 = sea).  Sea is 0 (no change at sea); the coast is feathered so no
coastline edge shows; the level is capped at CAP so ice sheets (Greenland, Antarctica: ~0.9) keep today's behaviour.

Run once (the result is committed):  python pipeline/make_clear_ground.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageFilter

from cloud_mask import standalone_cloud_score

ASSETS = Path(__file__).parent / "assets"
W, H = 4096, 2048
CAP = 0.5            # bright desert is ~0.4; above this is ice/snow, left alone
COAST_BLUR_PX = 6
BLUE_MARBLE = ("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0"
               "&LAYERS=BlueMarble_NextGeneration&CRS=EPSG:4326&BBOX=-90,-180,90,180"
               f"&WIDTH={W}&HEIGHT={H}&FORMAT=image/jpeg")


def main() -> None:
    r = requests.get(BLUE_MARBLE, timeout=300)
    r.raise_for_status()
    rgb = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
    assert rgb.shape == (H, W, 3), rgb.shape
    level = np.minimum(standalone_cloud_score(rgb), CAP)

    land = (np.load(ASSETS / "sea_mask_4096x2048.npz")["a"] == 0).astype(np.uint8) * 255
    land = np.asarray(Image.fromarray(land).filter(ImageFilter.GaussianBlur(COAST_BLUR_PX)), np.float32) / 255

    out = np.round(level * land * 255).astype(np.uint8)
    np.savez_compressed(ASSETS / "clear_ground_4096x2048.npz", a=out)
    print(f"wrote clear_ground_4096x2048.npz: land mean {out[land > .5].mean() / 255:.3f}, max {out.max() / 255:.2f}")


if __name__ == "__main__":
    main()
