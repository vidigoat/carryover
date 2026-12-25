"""carryover: move existing work between the original scroll scans and their December 2026 reconstructions."""
import argparse
import glob
import json
import os
import sys

import numpy as np


def main(argv=None):
    from . import __version__
    p = argparse.ArgumentParser(prog="carryover", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="cmd", required=True)

    def linked(q):
        q.add_argument("--from", dest="src", help="id of the volume the data was made on, e.g. 20250804134230; default: what the file says")
        q.add_argument("--to", dest="dst", help="id of the volume to move it to, e.g. 20261223201937; default: its counterpart in the shipped links")
        q.add_argument("--link", help="use this transform.json instead of a shipped link; add --from or --to to say which way")
        q.add_argument("--inverse", action="store_true", help="apply the link backwards")

    q = s.add_parser("links", help="list the shipped links and their measured error")
    q.add_argument("scroll", nargs="?", help="show the old-to-new matrix of this scroll, to paste into VC3D")
    q = s.add_parser("surface", help="move tifxyz surfaces; one folder, or a folder of them")
    q.add_argument("input", help="folder, or key in the open data starting with PHerc"); q.add_argument("output"); linked(q)
    q = s.add_parser("published", help="fetch every published surface of a scroll and move it to the new scan")
    q.add_argument("scroll", help="e.g. PHerc0814"); q.add_argument("output")
    q.add_argument("--check", type=int, default=0, metavar="N", help="also measure the fit at N places of each surface")
    q = s.add_parser("dataset", help="training pieces for ink models: layers of the new scan with the published ink labels. Without a segment: list the pieces")
    q.add_argument("scroll", help="e.g. PHerc0139"); q.add_argument("segment", nargs="?", help="id or part of the name, as listed"); q.add_argument("output", nargs="?")
    q.add_argument("--label", choices=["reviewed", "model, finer scan", "model, old scan", "model, new scan"], help="kind of label; default: the best there is")
    q.add_argument("--layers", type=int, default=21, help="odd; default 21")
    q.add_argument("--max-mpx", type=float, default=0, metavar="N", help="only the window of N million pixels with the most ink; default: the whole labelled area")
    q = s.add_parser("points", help="move VC3D point collections or an umbilicus file")
    q.add_argument("input"); q.add_argument("output"); linked(q)
    q = s.add_parser("volume", help="move a prediction or label OME-Zarr onto the target volume's grid")
    q.add_argument("input"); q.add_argument("output"); linked(q)
    q.add_argument("--target", help="target volume, if not the one of the link (path, https address, or bucket key starting with PHerc)")
    q.add_argument("--box", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"), help="only this region, in target voxels")
    q.add_argument("--labels", action="store_true", help="nearest neighbour, for class labels")
    q.add_argument("--source-scale", type=int, help="voxel size of the source in voxels of its volume, if it cannot be worked out")
    q.add_argument("--levels", type=int, default=5); q.add_argument("--workers", type=int, default=4)
    q = s.add_parser("serve", help="show the new scan in the voxels of the old one as an OME-Zarr on this computer, so nothing needs to be moved")
    q.add_argument("scroll", nargs="?", help="e.g. PHerc0814")
    q.add_argument("--frame", choices=["old", "new"], default="old", help="whose voxels to use. old: the new scan in old voxels (default); new: the old scan in new voxels")
    q.add_argument("--port", type=int, default=8740); q.add_argument("--host", default="127.0.0.1", help="default: only this computer can connect")
    q.add_argument("--old", help="old volume, if not the one of the shipped link (id, path, https address or bucket key)")
    q.add_argument("--new", help="new volume, likewise"); q.add_argument("--link", help="transform.json between the two, as carryover register writes it")
    q.add_argument("--cache", help="folder for finished chunks; default: ~/.cache/carryover"); q.add_argument("--cache-gb", type=float, default=10, help="its largest size; 0: none")
    q.add_argument("--threads", type=int, default=4, help="chunks computed at the same time"); q.add_argument("--cors", action="store_true", help="let web pages read it, for Neuroglancer")
    q.add_argument("--cubic", action="store_true", help="cubic instead of linear interpolation: keeps more of the finest detail, two to five times the computing")
    q.add_argument("--save", metavar="OUT", help="do not serve: write the region of --box to this OME-Zarr")
    q.add_argument("--box", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"), help="with --save, in voxels of the frame")
    q = s.add_parser("check", help="measure how well a moved surface fits the target scan, from the CT itself")
    q.add_argument("before"); q.add_argument("after"); q.add_argument("--old", help="volume of `before`, if the surface does not say")
    q.add_argument("--new", help="volume of `after`, if the surface does not say"); q.add_argument("--places", type=int, default=40)
    q.add_argument("--picture", help="also write cuts through the sheet to this PNG")
    q = s.add_parser("register", help="measure a link between two reconstructions of one scan")
    q.add_argument("old"); q.add_argument("new"); q.add_argument("output"); q.add_argument("--bands", type=int, default=40)
    a = p.parse_args(argv)
    try:
        return run(a)
    except (KeyError, ValueError, OSError, RuntimeError) as e:
        print("error:", e if isinstance(e, OSError) or not e.args else e.args[0], file=sys.stderr)
        return 1


def _source(name, known):
    """The scan a file says it was made on: from its meta.json, or from the volume id in its name."""
    said = []
    for d in [name] + sorted(glob.glob(os.path.join(glob.escape(name), "*")))[:50]:
        m, t = os.path.join(d, "meta.json"), None
        if os.path.exists(m):
            with open(m) as f:
                t = json.load(f).get("target_volume")
        said.append(str(t or os.path.basename(d.rstrip("/"))))
    found = {k for k in known for t in said if k in t}
    return found.pop() if len(found) == 1 else None


def _link(a):
    from .link import Link, find
    if a.link:
        l = Link.read(a.link)
        if not (a.src or a.dst):
            raise ValueError(f"{a.link} joins {l.src[:14]} and {l.dst[:14]}: say which way with --from or --to")
        fits = [k for k in (l, l.inverse()) if (not a.src or k.src[:14] in a.src) and (not a.dst or k.dst[:14] in a.dst)]
        if len(fits) != 1:
            raise ValueError(f"{a.link} joins {l.src[:14]} and {l.dst[:14]}, not --from {a.src} --to {a.dst}")
        l = fits[0]
    else:
        from .link import catalogue
        pairs = [(k.src[:14], k.dst[:14]) for k in catalogue()]
        src = a.src or (None if a.inverse else _source(a.input, {v for k in pairs for v in k}))
        if not src:
            raise ValueError(f"{a.input} does not say which volume it was made on: give --from (carryover links lists the ids)")
        other = [n if o in src else o for n, o in pairs if o in src or n in src]
        if not a.dst and len(other) != 1:
            raise ValueError(f"no shipped link for volume {src}: give --to or --link")
        l = find(src, a.dst or other[0])
    l = l.inverse() if a.inverse else l
    print(f"moving from volume {l.src[:14]} to {l.dst[:14]}", file=sys.stderr)
    return l


def run(a):
    from . import check, items, link, published
    if a.cmd == "links" and a.scroll:
        name = a.scroll.lower().removeprefix("pherc")
        found = [l for l in link.catalogue() if l.info.get("scroll", "").lower().removeprefix("pherc") == name]
        if not found:
            raise ValueError(f"no shipped link for {a.scroll}; carryover links lists them")
        for l in found:
            print(f"from {l.dst} to {l.src}, matrix only", file=sys.stderr)
            for row in np.linalg.inv(np.vstack([np.asarray(l.matrix)[:3], [0, 0, 0, 1]]))[:3]:
                print(*(f"{v:.9g}" for v in row))
        return 0
    if a.cmd == "links":
        print(f"{'old volume':<16}{'new volume':<16}{'without link':>20}{'with link, held out':>22}{'  shape                   scroll     made by'}")
        print(f"{'':32}{'median / max px':>20}{'median / p95 px':>22}")
        for l in sorted(link.catalogue(), key=lambda l: l.info.get("scroll", "")):
            i = l.info
            print(f"{l.dst[:14]:<16}{l.src[:14]:<16}{i['no_link']['median']:>12.1f} /{i['no_link']['max']:>6.1f}{i['error']['median']:>14.2f} /{i['error']['p95']:>6.2f}"
                  f"  {' + '.join(['matrix'] + ['spline'] * bool(l.spline) + ['step'] * bool(i.get('helix'))):<22}  {i.get('scroll', ''):<11}{i.get('made_by', '')}")
        return 0
    if a.cmd == "surface":
        l = _link(a)
        if a.input.startswith("PHerc") and not os.path.exists(a.input):  # a surface in the open data
            import tempfile
            with tempfile.TemporaryDirectory() as t:
                _agrees(a.input, published.fetch(a.input.rstrip("/") + "/", t), l)
                print(json.dumps(dict(surface=a.input, output=a.output, **items.surface(t, a.output, l))))
            return 0
        many = [os.path.dirname(f) for f in sorted(glob.glob(os.path.join(a.input, "**", "x.tif"), recursive=True))]
        if not many:
            raise ValueError(f"{a.input}: no tifxyz surface (x.tif, y.tif, z.tif) found")
        bad = 0
        for d in many:
            o = a.output if d == a.input.rstrip("/") else os.path.join(a.output, os.path.relpath(d, a.input))
            try:
                _agrees(d, d, l)
                r = dict(surface=d, output=o, **items.surface(d, o, l))
            except (ValueError, OSError) as e:
                if len(many) == 1:
                    raise
                bad += 1                                                # one surface from another scan must not stop a folder
                print(f"skipped: {e}", file=sys.stderr)
                continue
            print(json.dumps(r), flush=True)
            _warn(r)
        return int(bad > 0)
    if a.cmd == "published":
        return _published(a)
    if a.cmd == "dataset":
        from . import dataset
        if a.segment and not a.output:
            raise ValueError("give an output folder too")
        if a.segment:
            m = dataset.build(a.scroll, a.segment, a.output, a.label, a.layers, a.max_mpx, log=lambda t: print(t, file=sys.stderr))
            print(json.dumps(dict(name=m["name"], label=m["label"]["kind"], **m["quality"]), indent=1))
            return 0
        found = dataset.pieces(a.scroll)
        for g, l in found:
            print(f"{l[0]['kind']:<20}{l[0]['um']:>6} um  {g['long_id']}")
        print(f"{len(found)} pieces with an ink label; the best kind of each is shown")
        return 0
    if a.cmd == "points":
        r = items.points(a.input, a.output, _link(a))
        print(json.dumps(r))
        _warn(r)
        return 0
    if a.cmd == "volume":
        l = _link(a)
        items.volume(a.input, a.output, l, published.resolve(a.target or l.dst[:14]), a.box, 0 if a.labels else 1, levels=a.levels, workers=a.workers, scale=a.source_scale)
        return 0
    if a.cmd == "serve":
        return _serve(a)
    if a.cmd == "check":
        known = {v[:14] for k in link.catalogue() for v in (k.src, k.dst)}
        a.old, a.new = a.old or _source(a.before, known), a.new or _source(a.after, known)
        if not (a.old and a.new):
            raise ValueError("the surfaces do not say which volumes they are on: give --old and --new")
        a.old, a.new = published.resolve(a.old), published.resolve(a.new)
        r, n = check.residual(a.before, a.old, a.after, a.new, a.places)
        if len(r) < 5:
            raise RuntimeError(f"only {len(r)} of {n} places could be matched; the surface may be far from the papyrus of the new scan")
        print(json.dumps(check.report(r, n), indent=1))
        if a.picture:
            check.picture([a.before, a.before, a.after], [a.old, a.new, a.new], ["old scan", "new scan, surface as it was", "new scan, surface moved"], a.picture)
        return 0
    if a.cmd == "register":
        from . import register
        for f in (a.output, a.output.removesuffix(".json") + ".info.json"):
            if os.path.exists(f):
                raise FileExistsError(f"{f} exists")
        os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
        a.old, a.new = published.resolve(a.old), published.resolve(a.new)
        x, y = register.measure(a.old, a.new, a.bands)
        t, r = register.document(x, y, a.old, a.new)
        register.save(a.output, t, r)
        print(json.dumps(r, indent=1))
        return 0


def _serve(a):
    from . import aligned, items, serve
    p = aligned.pair(a.scroll, a.frame, a.old, a.new, a.link)
    if bool(a.save) != bool(a.box):
        raise ValueError("--save and --box go together")
    if a.save:
        items.volume(p[0], a.save, p[2], p[1], a.box, 3 if a.cubic else 1, workers=a.threads, scale=1)
        return 0
    s = serve.server(*p, a.port, a.host, a.cache, a.cache_gb, a.threads, a.cors, a.cubic)
    v = s.chunks.volumes[0]
    print(f"volume {p[2].src[:14]} in the voxels of {p[2].dst[:14]}: {len(s.chunks.volumes)} levels, {v.shape} voxels (z, y, x)\nOpen this address:\n\n  {s.url}\n\nCtrl-C stops it.", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        s.server_close()
    return 0


def _warn(r):
    if r.get("outside_measured"):
        print(f"warning: {r['outside_measured']:.1%} lies outside the heights where this link was measured, or outside the scan; look before you use it", file=sys.stderr)


def _agrees(name, folder, l):
    """Refuse a surface that says it belongs to another volume than the link starts from."""
    import re
    m, said = os.path.join(folder, "meta.json"), None
    if os.path.exists(m):
        with open(m) as f:
            said = json.load(f).get("target_volume")
    if not said:
        said = (re.findall(r"-on-(\d{14})-", os.path.basename(name.rstrip("/"))) or [None])[0]
    if said and re.search(r"\d{14}", str(said)) and l.src[:14] not in str(said):
        raise ValueError(f"{name} is on volume {str(said)[:14]}, but the move starts from {l.src[:14]}")


def _published(a):
    import tempfile
    from . import check, items, link, published
    known = sorted({l.info["scroll"] for l in link.catalogue()})
    if a.scroll not in known:
        raise ValueError(f"unknown scroll {a.scroll}; linked scrolls: {', '.join(known)}")
    todo = [(l.inverse(), k) for l in link.catalogue() if l.info.get("scroll") == a.scroll for k in published.surfaces(a.scroll, l.dst[:14])]
    if not todo:
        raise ValueError(f"no surface of {a.scroll} is published on the old scan")
    bad = 0
    for l, key in todo:
        name = key.split("/")[-2]
        o = os.path.join(a.output, name.replace(l.src[:14], l.dst[:14]))
        done = os.path.exists(os.path.join(o, "meta.json"))             # written last, so its surface is complete
        if done and not a.check:
            continue
        try:
            with tempfile.TemporaryDirectory() as t:
                published.fetch(key, t)
                r = dict(surface=name, **(dict(already_moved=True) if done else items.surface(t, o, l)))
                if a.check:
                    old, new = (published.volume_key(a.scroll, v[:14]) for v in (l.src, l.dst))
                    m, n = check.residual(t, old, o, new, a.check)
                    r.update(check.report(m, n) if len(m) else dict(places_measured=0, places_tried=n))
        except (ValueError, OSError) as e:
            bad += 1
            print(f"skipped {name}: {e}", file=sys.stderr)
            continue
        print(json.dumps(r), flush=True)
        _warn(r)
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
