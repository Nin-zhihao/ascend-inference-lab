"""Count exact cache admissions for K input routes; never deserialize executable pickle."""

import hashlib, json, pickletools, sys, zipfile, struct
from pathlib import Path
from collections import OrderedDict

root = Path(sys.argv[1])
fixtures = root / "k-prefill-base.Gkm0el"
ranks = (root / "causal-cold-routes.json").read_bytes()
assert (
    hashlib.sha256(ranks).hexdigest()
    == "fc7c8657c0705e02a46e3a25f169677f1ac2b8cf74b66a8a2bc3f7b8d87dfc2a"
)
hot = json.loads(ranks)["rankings"]
hashes = json.loads((fixtures / "fixture-sha.json").read_bytes())["files"]
out = []
owned = 2 * 512 * 2048 + (1024 + 2048) * (4 + 2)
budget = 64 << 20
for name, sha in hashes.items():
    f = fixtures / name
    assert hashlib.sha256(f.read_bytes()).hexdigest() == sha
    layer = int(f.stem.split("l")[-1])
    cold = set(range(256)) - set(hot[str(layer)][:128])
    with zipfile.ZipFile(f) as z:
        vals = [
            v
            for op, v, _ in pickletools.genops(z.read("archive/data.pkl"))
            if op.name in ("BINUNICODE", "GLOBAL", "BININT1", "BININT2")
        ]
        i = vals.index("ids")
        assert vals[i : i + 10] == [
            "ids",
            "torch IntStorage",
            "1",
            8192,
            0,
            1024,
            8,
            8,
            1,
            "weights",
        ]
        assert z.read("archive/byteorder") == b"little"
        routes = struct.unpack("<8192i", z.read("archive/data/1"))
        assert all(0 <= v < 256 for v in routes)
    for chunk in (32, 64, 128, 256):
        cache = OrderedDict()
        hits = misses = jobs = 0
        for i in range(0, 1024, chunk):
            ids = routes[i * 8 : (i + chunk) * 8]
            active = sorted(set(ids) & cold)
            jobs += len(active)
            for eid in active:
                if eid in cache:
                    cache.move_to_end(eid)
                    hits += 1
                else:
                    misses += 1
                    if (len(cache) + 1) * owned > budget:
                        cache.popitem(last=False)
                    cache[eid] = True
        out.append(
            dict(
                layer=layer,
                chunk=chunk,
                cold_routes=sum(v in cold for v in routes),
                expert_jobs=jobs,
                pack_hits=hits,
                pack_admissions=misses,
                owned_bytes_constructed=misses * owned,
                peak_route_output_bytes=chunk * 8 * 2048 * 4,
            )
        )
print(
    json.dumps(
        dict(
            scope="Five frozen 1K prefills, cold cache on entry per layer, actual sorted expert order/static hot 128. Modeled K cache admissions; construction bytes are not measured DRAM traffic or service latency. Changing chunk requires precision/latency qualification.",
            pack_budget=budget,
            one_pack_owned=owned,
            rows=out,
        ),
        indent=2,
    )
)
