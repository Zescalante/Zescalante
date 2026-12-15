import json, urllib.request, datetime as dt
def post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode(),
          headers={"Content-Type": "application/json", "User-Agent": "probe"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())
L = "https://api.lsst.fink-portal.org/api/v1"
start = (dt.datetime.utcnow() - dt.timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S")
cols = "r:diaObjectId,r:ra,r:dec,r:band,r:psfFlux,r:midpointMjdTai,r:reliability,f:xm_tns_fullname,f:xm_tns_type,f:xm_tns_redshift,f:xm_mangrove_HyperLEDA_name,f:xm_legacydr8_zphot,f:clf_snnSnVsOthers_score,f:clf_earlySNIa_score"
for tag in ["snia_in_tns", "in_tns", "most_likely_sn", "sn_near_galaxy_candidate"]:
    try:
        t0 = dt.datetime.now()
        rec = post(L + "/tags", {"tag": tag, "n": 300, "startdate": start, "columns": cols})
        print(f"### {tag}: {len(rec)} alerts in {(dt.datetime.now()-t0).seconds}s")
        named = {}
        for x in rec:
            nm = x.get("f:xm_tns_fullname")
            if nm and nm != "nan":
                named.setdefault(nm, x)
        print("   distinct TNS names:", len(named))
        for nm, x in list(named.items())[:8]:
            print("   ", nm, x.get("f:xm_tns_type"), x.get("f:xm_tns_redshift"), x.get("r:band"),
                  round(31.4 - 2.5 * __import__("math").log10(max(x["r:psfFlux"], 1)), 2) if x.get("r:psfFlux") else None,
                  x.get("r:midpointMjdTai"), x.get("f:xm_mangrove_HyperLEDA_name"))
        if not named and rec:
            x = rec[0]; print("    first:", {k: x.get(k) for k in cols.split(",")})
        mjds = [x["r:midpointMjdTai"] for x in rec if x.get("r:midpointMjdTai")]
        if mjds: print("    mjd range", min(mjds), max(mjds))
    except Exception as e:
        print(f"### {tag}: ERROR {e}")
