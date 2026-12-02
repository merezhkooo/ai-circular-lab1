"""ЛР1, завдання 4. Первинний огляд ортофотоплану БПЛА (варіант 11).

Запуск:  python data_review.py data/6268360359de8f00070b329f.tif
Основний шлях – rasterio (як у лістингу 1.1). Якщо rasterio не встановлено,
використовується резервний читач: tifffile + Pillow (декодування JPEG-тайлів COG).
"""
import io
import sys

import matplotlib.pyplot as plt
import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/6268360359de8f00070b329f.tif"
OVR = 4  # коефіцієнт зменшення для гістограм (рівень огляду 1:4)

# Об'єкти, виміряні на повній роздільній здатності (пікселі; див. звіт, рис. 3)
OBJECTS = {
    "пакет дерев'яних рейок":     {"px": (78, 63), "nominal_m": None},
    "піддон EUR з вантажем":      {"px": (67, 44), "nominal_m": (1.20, 0.80)},
    "навіс над входом (обшивка)": {"px": (119, 97), "nominal_m": None},
    "стрічковий фундамент":       {"px": (22, None), "nominal_m": None},
}
CLASSES_SMIN = {"wood_beam": 0.10, "wood_board": 0.10, "wood_panel": 0.30, "wood_damaged": 0.10}


def read_with_rasterio(path):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        meta = dict(crs=src.crs.to_string(), epsg=src.crs.to_epsg(), width=src.width, height=src.height,
                    gsd=src.res[0], bounds=tuple(src.bounds), count=src.count, dtypes=src.dtypes,
                    compression=str(src.compression), overviews=src.overviews(1), tags=src.tags())
        shape = (src.height // OVR, src.width // OVR)
        rgb = src.read([1, 2, 3], out_shape=(3, *shape), resampling=Resampling.average)
        mask = src.dataset_mask(out_shape=shape) > 0
    return meta, np.moveaxis(rgb, 0, -1), mask


def read_with_tifffile(path):
    import tifffile
    from PIL import Image
    with tifffile.TiffFile(path) as tf:
        p0 = tf.pages[0]
        sx = p0.tags["ModelPixelScaleTag"].value[0]
        tp = p0.tags["ModelTiepointTag"].value
        keys = p0.tags["GeoKeyDirectoryTag"].value
        epsg = next(keys[k + 3] for k in range(4, len(keys), 4) if keys[k] == 3072)
        W, H = p0.shape[1], p0.shape[0]
        # шукаємо RGB-огляд і маску потрібного розміру
        rgb_page = next(p for p in tf.pages if p.shape[:2] == (-(-H // OVR), -(-W // OVR)) and p.ndim == 3)
        mask_page = next(p for p in tf.pages if p.shape[:2] == (-(-H // OVR), -(-W // OVR)) and p.ndim == 2)
        tables = rgb_page.tags["JPEGTables"].value
        h, w = rgb_page.shape[:2]
        th, tw = rgb_page.tilelength, rgb_page.tilewidth
        ntx = -(-w // tw)
        rgb = np.zeros((h, w, 3), np.uint8)
        fh = tf.filehandle
        for i, (off, cnt) in enumerate(zip(rgb_page.dataoffsets, rgb_page.databytecounts)):
            fh.seek(off)
            jpg = tables[:-2] + fh.read(cnt)[2:]
            tile = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
            y, x = (i // ntx) * th, (i % ntx) * tw
            rgb[y:y + th, x:x + tw] = tile[:min(th, h - y), :min(tw, w - x)]
        mask = mask_page.asarray()
        meta = dict(crs=p0.tags["GeoAsciiParamsTag"].value.strip("|").split("|")[0], epsg=epsg,
                    width=W, height=H, gsd=sx, bounds=(tp[3], tp[4] - H * sx, tp[3] + W * sx, tp[4]),
                    count=3, compression="JPEG (YCbCr 4:2:0)", software=p0.tags["Software"].value)
    return meta, rgb, mask


try:
    meta, rgb, mask = read_with_rasterio(PATH)
    reader = "rasterio"
except ImportError:
    meta, rgb, mask = read_with_tifffile(PATH)
    reader = "tifffile"

gsd = meta["gsd"]
print(f"читач: {reader}")
print(f"СК: {meta['crs']} (EPSG:{meta['epsg']})")
print(f"розмір: {meta['width']} x {meta['height']} пкс = {meta['width']*gsd:.1f} x {meta['height']*gsd:.1f} м")
print(f"GSD = {gsd*100:.2f} см; межі: {np.round(meta['bounds'], 2)}")
print(f"частка валідних пікселів: {mask.mean()*100:.1f} %  ->  {mask.mean()*meta['width']*meta['height']*gsd**2/1e4:.2f} га")

print("\nВимірювання об'єктів:")
for name, o in OBJECTS.items():
    L, S = o["px"]
    s = f"{L} пкс = {L*gsd:.2f} м" + (f"; {S} пкс = {S*gsd:.2f} м" if S else "")
    if o["nominal_m"]:
        s += f"  (номінал {o['nominal_m'][0]} м, відхилення {(L*gsd/o['nominal_m'][0]-1)*100:+.0f} %)"
    print(f"  {name}: {s}")

print("\nПікселів уздовж меншої сторони s_min (умова 1.6):")
for cls, smin in CLASSES_SMIN.items():
    npx = smin / gsd
    level = "сегментація" if npx >= 30 else "детектування" if npx >= 10 else "факт наявності" if npx >= 3 else "не видно"
    print(f"  {cls}: s_min={smin} м -> {npx:.1f} пкс ({level}); потрібна GSD: <= {smin/10*100:.1f} см (n=10), <= {smin/30*100:.2f} см (n=30)")

v = rgb[mask]
print("\nСтатистика каналів (валідні пікселі, огляд 1:%d):" % OVR)
for i, c in enumerate("RGB"):
    print(f"  {c}: mean={v[:, i].mean():.1f} std={v[:, i].std():.1f} p1={np.percentile(v[:, i], 1):.0f} "
          f"p99={np.percentile(v[:, i], 99):.0f} насичених(255)={(v[:, i] == 255).mean()*100:.3f} %")

for i, (c, lab) in enumerate(zip(["tab:red", "tab:green", "tab:blue"], "RGB")):
    plt.hist(v[:, i], bins=128, range=(0, 256), histtype="step", color=c, density=True, label=lab)
plt.xlabel("значення каналу"); plt.ylabel("частка пікселів"); plt.legend()
plt.savefig("hist_rgb.png", dpi=150, bbox_inches="tight")
print("\nгістограми збережено: hist_rgb.png")
