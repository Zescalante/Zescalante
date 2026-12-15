import json, urllib.request
def get(url, data=None, n=1500, quiet=False):
    try:
        req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None,
              headers={"Content-Type": "application/json", "User-Agent": "probe"})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read().decode("utf-8", "replace")
            if not quiet:
                print(f"### {url} {data or ''} -> {r.status}, {len(body)} bytes\n{body[:n]}\n")
            return body
    except Exception as e:
        print(f"### {url} {data or ''} -> ERROR {e}\n")
L = "https://api.lsst.fink-portal.org/api/v1"
Z = "https://api.ztf.fink-portal.org/api/v1"
get(L + "/tags", n=4000)
tags = []
try:
    t = json.loads(get(L + "/tags", quiet=True))
    tags = list(t) if isinstance(t, dict) else [x if isinstance(x, str) else json.dumps(x) for x in t]
except Exception as e:
    print("tags parse", e)
for tag in [x for x in tags if any(k in x.lower() for k in ("sn", "extragal", "transient", "galax", "host"))][:4]:
    b = get(L + "/tags", {"tag": tag, "n": 3}, n=300)
    try:
        rec = json.loads(b)
        if rec:
            print("KEYS", tag, sorted(rec[0].keys())[:200])
            print("SAMPLE", {k: v for k, v in rec[0].items() if not isinstance(v, (list, dict)) and len(str(v)) < 80})
    except Exception as e:
        print("parse", e)
b = get(Z + "/latests", {"class": "SN candidate", "n": 3}, quiet=True)
rec = json.loads(b)
print("ZTF KEYS", sorted(rec[0].keys()))
print("ZTF SAMPLE", {k: v for k, v in rec[0].items() if k.startswith(("i:objectId", "i:ra", "i:dec", "i:magpsf", "i:fid", "i:jd", "d:tns", "v:", "d:mangrove", "d:roid", "d:rf_snia", "d:snn"))})
get(Z + "/classes", n=3000)
get(Z + "/resolver", {"resolver": "tns", "name": rec[0]["i:objectId"], "reverse": True}, n=800)
