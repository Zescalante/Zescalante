import json, urllib.request, urllib.parse, datetime as dt
def get(url, data=None, n=1500):
    try:
        req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None,
              headers={"Content-Type": "application/json", "User-Agent": "probe"})
        with urllib.request.urlopen(req, timeout=40) as r:
            body = r.read().decode("utf-8", "replace")
            print(f"### {url} {data or ''} -> {r.status}, {len(body)} bytes\n{body[:n]}\n")
            return body
    except Exception as e:
        print(f"### {url} {data or ''} -> ERROR {e}\n")
for u in ["https://api.lsst.fink-portal.org/swagger.json", "https://api.lsst.fink-portal.org/apispec_1.json",
          "https://api.ztf.fink-portal.org/swagger.json", "https://api.fink-portal.org/swagger.json"]:
    b = get(u, n=200)
    if b and b.strip().startswith("{"):
        spec = json.loads(b)
        defs = spec.get("definitions", {})
        for p, v in spec.get("paths", {}).items():
            for m, d in v.items():
                if not isinstance(d, dict):
                    continue
                params = []
                for x in d.get("parameters", []):
                    if "schema" in x and "$ref" in x["schema"]:
                        ref = x["schema"]["$ref"].split("/")[-1]
                        props = defs.get(ref, {}).get("properties", {})
                        params += [f"{k}: {str(pv.get('description',''))[:90]}" for k, pv in props.items()]
                    else:
                        params.append(x.get("name"))
                print("   ", m.upper(), p, d.get("summary", ""))
                if any(k in p for k in ("latest", "tag", "class", "object", "anomal", "statistic", "resolver")):
                    for q in params:
                        print("        -", q)
get("https://api.ztf.fink-portal.org/api/v1/latests", {"class": "SN candidate", "n": "3"}, 2500)
get("https://api.ztf.fink-portal.org/api/v1/latests", {"class": "Early SN Ia candidate", "n": "3"}, 2500)
get("https://api.alerce.online/ztf/v1/objects?classifier=lc_classifier&class=SNIa&order_by=lastmjd&order_mode=DESC&page_size=3", None, 2000)
get("https://ssd-api.jpl.nasa.gov/cad.api?date-min=now&date-max=%2B7&dist-max=5LD&sort=dist", None, 1500)
