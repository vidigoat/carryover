"""Published surfaces of the open data, straight onto the new scan."""
import os
import re
import urllib.parse

from .volume import BUCKET, _http


def folders(prefix):
    out, token = [], ""
    while True:
        u = f"{BUCKET}?list-type=2&delimiter=/&prefix={urllib.parse.quote(prefix)}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        x = _http(u).decode()
        out += re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", x)
        t = re.search(r"<NextContinuationToken>([^<]+)", x)
        if not t:
            return out
        token = t[1]


def surfaces(scroll, volume):
    """Keys of every published tifxyz of `scroll` that is in the voxels of `volume`."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as e:
        m = list(e.map(lambda s: folders(s + "mesh/"), folders(f"{scroll}/segments/")))
    return [k for g in m for k in g if f"-on-{volume}-" in k and k.endswith(".tifxyz/")]


def fetch(key, out):
    os.makedirs(out, exist_ok=True)
    for f in ("x.tif", "y.tif", "z.tif", "meta.json"):
        b = _http(BUCKET + urllib.parse.quote(key + f))
        if b is None:
            if f == "meta.json":
                continue
            raise OSError(f"{key}{f} is missing in the open data")
        with open(os.path.join(out, f), "wb") as h:
            h.write(b)
    return out


def volume_key(scroll, volume):
    """Bucket key of the volume with this id; the plain zarr if there is one."""
    v = [k for k in folders(f"{scroll}/volumes/") if k.split("/")[2].startswith(volume)]
    if not v:
        raise KeyError(f"{scroll} has no volume {volume}")
    return sorted(v, key=lambda k: "vcd3d" in k)[0]


def links(scroll):
    """The organisers' links of a scroll, newest revision of each pair."""
    import json
    from .link import Link
    new = {}
    for k in folders(f"{scroll}/transforms/"):
        m = re.fullmatch(r"(\d{14})-to-(\d{14})-r(\d+)", k.split("/")[-2])
        if m:
            new[m[1], m[2]] = max(new.get((m[1], m[2]), (0, "")), (int(m[3]), k))
    out = []
    for (moving, fixed), (_, k) in new.items():
        b = _http(BUCKET + k + "fit/transform.json") or _http(BUCKET + k + "transform.json")
        if b:
            d = json.loads(b)
            d["fixed_volume"] = fixed                                   # some files hold a scan name here instead
            out.append(Link.parse(d, moving, dict(scroll=scroll)))
    return out


def resolve(volume):
    """A volume path as given, or the bucket key for a bare 14-digit id of a linked scroll."""
    if not re.fullmatch(r"\d{14}", str(volume)):
        return volume
    from .link import catalogue
    s = {l.info.get("scroll") for l in catalogue() if volume in (l.src[:14], l.dst[:14])}
    for scroll in sorted(s) or sorted({l.info["scroll"] for l in catalogue()}):
        try:
            return volume_key(scroll, volume)
        except KeyError:
            continue
    raise KeyError(f"no volume {volume} on the linked scrolls; give its path")
