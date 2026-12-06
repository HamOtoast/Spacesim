#!/usr/bin/env python3
"""Download real planetary data and convert it into the game's asset formats.

Outputs (in assets/):
  <body>.hmap         elevation: magic b"HMAP1", u32 width, u32 height,
                      f32 scale, f32 offset, then width*height i16 (little endian).
                      metres = i16 * scale + offset, relative to the body's
                      reference radius. Row 0 = north pole edge, column 0 = 0°E
                      (east-positive planetocentric longitude), pixel-centred samples.
  <body>_color.jpg    equirectangular colour map, same lon/lat layout as above.

Sources (all public):
  Elevation
    Earth   NOAA ETOPO1 (ice surface) via ERDDAP griddap          metres, sea level
    Moon    NASA SVS CGI Moon Kit, LRO LOLA ldem_16 (16 px/deg)    km rel. 1737.4 km
    Mars    MGS MOLA MEGDR meg016 (16 px/deg)                       metres rel. areoid
    Mercury USGS MESSENGER global DEM 665 m                         metres rel. 2440 km
    Venus   USGS Magellan global topography 4641 m                  metres rel. 6051.8 km
  Colour (Solar System Scope, CC BY 4.0, based on NASA imagery)

Usage: python3 tools/fetch_assets.py   (run from the repo root; re-runs skip finished files)
"""

import io
import os
import struct
import sys
import urllib.request

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
CACHE = os.path.join(ROOT, "target", "asset_cache")
HMAP_W, HMAP_H = 2048, 1024

SSS = "https://www.solarsystemscope.com/textures/download/"


def download(url, name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    print(f"  downloading {url}", flush=True)
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)
    return path


def shift_to_zero_east(a):
    """Maps whose left edge is 180°W → left edge 0°E."""
    return np.roll(a, -a.shape[1] // 2, axis=1)


def resample(a, w, h):
    """Area-average down (or bilinear up) a float array to w x h."""
    img = Image.fromarray(a.astype(np.float32), mode="F")
    return np.asarray(img.resize((w, h), Image.BOX if a.shape[1] > w else Image.BILINEAR), dtype=np.float64)


def write_hmap(name, metres):
    lo, hi = float(np.nanmin(metres)), float(np.nanmax(metres))
    metres = np.nan_to_num(metres, nan=0.0)
    offset = (lo + hi) / 2.0
    scale = max((hi - lo) / 65000.0, 1e-3)
    q = np.clip(np.round((metres - offset) / scale), -32767, 32767).astype("<i2")
    path = os.path.join(ASSETS, name + ".hmap")
    with open(path, "wb") as f:
        f.write(b"HMAP1")
        f.write(struct.pack("<IIff", q.shape[1], q.shape[0], scale, offset))
        f.write(q.tobytes())
    print(f"  wrote {path}: {q.shape[1]}x{q.shape[0]}, {lo:.0f} .. {hi:.0f} m")


def write_color(name, img, width):
    img = img.convert("RGB")
    a = shift_to_zero_east(np.asarray(img))
    out = Image.fromarray(a).resize((width, width // 2), Image.LANCZOS)
    path = os.path.join(ASSETS, name + ".jpg")
    out.save(path, quality=88, optimize=True)
    print(f"  wrote {path}")


def exists(name):
    return os.path.exists(os.path.join(ASSETS, name))


# ----------------------------------------------------------------- elevation

def earth_height():
    if exists("earth.hmap"):
        return
    print("Earth elevation (ETOPO1)")
    stride = 10  # 1 arc-minute * 10 = 1/6 degree
    url = ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv?"
           f"altitude%5B(-90):{stride}:(90)%5D%5B(-180):{stride}:(180)%5D")
    path = download(url, "etopo_stride10.csv")
    lats, lons, vals = [], [], []
    with open(path) as f:
        f.readline(); f.readline()  # header + units
        data = np.loadtxt(f, delimiter=",")
    lat = data[:, 0]; lon = data[:, 1]; alt = data[:, 2]
    ulat = np.unique(lat); ulon = np.unique(lon)
    grid = alt.reshape(len(ulat), len(ulon))          # lat ascending, lon -180..180
    if ulon[-1] - ulon[0] >= 359.99:                   # drop duplicated 180° column
        grid = grid[:, :-1]
    grid = grid[::-1, :]                               # north first
    grid = shift_to_zero_east(grid)
    write_hmap("earth", resample(grid, HMAP_W, HMAP_H))


def moon_height():
    if exists("moon.hmap"):
        return
    print("Moon elevation (LRO LOLA)")
    path = download("https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/ldem_16.tif", "ldem_16.tif")
    km = np.asarray(Image.open(path), dtype=np.float64)   # km rel. 1737.4 km, centred on 0°
    write_hmap("moon", resample(shift_to_zero_east(km * 1000.0), HMAP_W, HMAP_H))


def mars_height():
    if exists("mars.hmap"):
        return
    print("Mars elevation (MGS MOLA MEGDR)")
    url = "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/mgsl_300x/meg016/megt90n000eb.img"
    path = download(url, "megt90n000eb.img")
    a = np.fromfile(path, dtype=">i2").astype(np.float64).reshape(2880, 5760)  # left edge 0°E
    write_hmap("mars", resample(a, HMAP_W, HMAP_H))


def usgs_height(name, url, cache_name):
    if exists(name + ".hmap"):
        return
    print(f"{name.capitalize()} elevation (USGS)")
    path = download(url, cache_name)
    img = Image.open(path)
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a[:, :, 0]
    a[a < -30000] = np.nan                                 # nodata
    write_hmap(name, resample(shift_to_zero_east(a), HMAP_W, HMAP_H))


# -------------------------------------------------------------------- colour

COLOR = [
    ("sun_color", "8k_sun.jpg", 2048),
    ("mercury_color", "8k_mercury.jpg", 4096),
    ("venus_color", "4k_venus_atmosphere.jpg", 2048),
    ("venus_surface_color", "8k_venus_surface.jpg", 2048),
    ("earth_color", "8k_earth_daymap.jpg", 4096),
    ("earth_night", "8k_earth_nightmap.jpg", 4096),
    ("earth_clouds", "8k_earth_clouds.jpg", 4096),
    ("moon_color", "8k_moon.jpg", 4096),
    ("mars_color", "8k_mars.jpg", 4096),
    ("jupiter_color", "8k_jupiter.jpg", 4096),
    ("saturn_color", "8k_saturn.jpg", 2048),
    ("uranus_color", "2k_uranus.jpg", 2048),
    ("neptune_color", "2k_neptune.jpg", 2048),
    ("stars", "8k_stars_milky_way.jpg", 4096),
]


def colors():
    for name, src, width in COLOR:
        if exists(name + ".jpg"):
            continue
        print(f"{name}")
        try:
            path = download(SSS + src, src)
            write_color(name, Image.open(path), width)
        except Exception as e:  # keep going; the game falls back to flat colours
            print(f"  !! failed: {e}")
    if not exists("saturn_rings.png"):
        try:
            path = download(SSS + "8k_saturn_ring_alpha.png", "8k_saturn_ring_alpha.png")
            Image.open(path).convert("RGBA").resize((1024, 64), Image.LANCZOS).save(os.path.join(ASSETS, "saturn_rings.png"))
            print("  wrote saturn_rings.png")
        except Exception as e:
            print(f"  !! rings failed: {e}")


def main():
    os.makedirs(ASSETS, exist_ok=True)
    steps = [
        earth_height,
        moon_height,
        mars_height,
        lambda: usgs_height("venus", "https://planetarymaps.usgs.gov/mosaic/Venus_Magellan_Topography_Global_4641m_v02.tif", "venus_topo.tif"),
        lambda: usgs_height("mercury", "https://planetarymaps.usgs.gov/mosaic/Mercury_Messenger_USGS_DEM_Global_665m_v2.tif", "mercury_dem.tif"),
        colors,
    ]
    failed = 0
    for step in steps:
        try:
            step()
        except Exception as e:
            failed += 1
            print(f"  !! step failed: {e}", file=sys.stderr)
    print("done" if not failed else f"done with {failed} failures")


if __name__ == "__main__":
    main()
