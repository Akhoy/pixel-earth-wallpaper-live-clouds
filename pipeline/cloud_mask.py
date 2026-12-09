"""Derive a grayscale cloud-density mask from true-color imagery.

Heuristic: clouds are bright AND low-saturation (white/gray). Land and
ocean are comparatively saturated (green/brown/blue). So:

    cloud = brightness * (1 - saturation)

with a slight gamma push so partial/thin cloud doesn't wash out to gray.
"""
import numpy as np


def standalone_cloud_score(rgb: np.ndarray) -> np.ndarray:
    """rgb: HxWx3 uint8. The reference-free cloud score 0..1 (bright and unsaturated == cloud), see
    rgb_to_cloud_mask.  Also used by make_clear_ground.py to score cloud-free ground the same way."""
    arr = rgb.astype(np.float32)
    maxc = arr.max(axis=-1)
    minc = arr.min(axis=-1)
    saturation = np.where(maxc > 0, (maxc - minc) / np.clip(maxc, 1e-6, None), 0.0)
    cloud = np.clip((maxc / 255.0) * (1.0 - saturation), 0.0, 1.0)
    # Exponent 1.6 (heavily compressive) was tuned for a since-reverted
    # architecture where this mask was painted a second time on top of a
    # live true-color day texture (DayMapProvider), to avoid double-
    # brightening cloud already visible in that photo. The day surface is
    # back to the static bundled basemap now, so that reason no longer
    # applies -- and 1.6 was, as a side effect, squashing real moderate/
    # thin cloud into thin, patchy streaks (verified: a solid frontal
    # cloud band off South America read as a thin eroded line instead of
    # the thick mass NASA's own photo shows).
    #
    # 1.2 recovers most of that lost thickness/texture while keeping
    # enough separation that bare desert (Sahara/Arabia) still reads
    # clearly darker than genuine storm cloud (measured ratio 0.85 vs.
    # 0.94 at the old pre-DayMapProvider value of 0.8, where desert and
    # storm cloud become nearly indistinguishable -- the exact problem
    # that got this exponent added in the first place). Values near 1.0
    # (dense storm-top cloud) stay close to unchanged either way, so the
    # night-side storm gate in earth.frag (fires above cloudColor
    # 0.72-0.82) still clears normally.
    return cloud ** 1.2


def rgb_to_cloud_mask(rgb: np.ndarray, clear_ground=None) -> np.ndarray:
    """rgb: HxWx3 uint8. Returns HxW uint8 grayscale cloud density (the reference-free score: bright and unsaturated
    == cloud).

    clear_ground (HxW float 0..1, see make_clear_ground.py): the score cloud-free LAND gets on its own (0 at sea).
    It is subtracted, and the rest stretched back to 0..1, so bright bare ground (deserts) no longer reads as a thin
    cloud veil while real cloud on top of it still does.
    """
    cloud = standalone_cloud_score(rgb)
    if clear_ground is not None:
        cloud = np.clip((cloud - clear_ground) / (1.0 - clear_ground), 0.0, 1.0)
    return (cloud * 255.0).astype(np.uint8)
