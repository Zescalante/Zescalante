#!/usr/bin/env python3
"""Pick last night's supernova for the banner -> data/transient.json.

Uses the public REST API of the Fink alert broker (no key needed), which
classifies the alert stream of the Vera C. Rubin Observatory (LSST):

1. `snia_in_tns`: alerts on spectroscopically confirmed Type Ia supernovae
   registered with the Transient Name Server. From the last three nights,
   take the nearest one (lowest redshift) with a positive detection.
2. Otherwise `most_likely_sn`: supernova candidates with a TNS name,
   brightest first.
3. Otherwise Fink's ZTF "SN candidate" stream, named through Fink's TNS
   resolver.

A supernova shown in the last 30 days is skipped in favour of the next
best one (Rubin re-observes the same nearby events night after night); the
list of recently shown events travels inside transient.json. If the APIs are
down, the previous file is left alone; the renderer only draws a supernova
seen in the last 7 days.

Usage: python scripts/fetch_transient.py [--out data/transient.json]
"""
import argparse
import datetime as dt
import json
import math
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LSST = "https://api.lsst.fink-portal.org/api/v1"
ZTF = "https://api.ztf.fink-portal.org/api/v1"
LSST_COLS = ("r:diaObjectId,r:band,r:psfFlux,r:midpointMjdTai,f:xm_tns_fullname,"
             "f:xm_tns_type,f:xm_tns_redshift")
MJD0 = dt.datetime(1858, 11, 17, tzinfo=dt.timezone.utc)


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "User-Agent": "galaxy-cluster-banner"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read())


def ab_mag(flux_njy):
    return 31.4 - 2.5 * math.log10(flux_njy)


def lookback_gyr(z, h0=70.0, om=0.3):
    """Light-travel time in a flat LambdaCDM universe (Gyr)."""
    hubble_time = 977.8 / h0
    steps = 400
    total = 0.0
    for i in range(steps):
        zz = (i + 0.5) * z / steps
        total += 1 / ((1 + zz) * math.sqrt(om * (1 + zz) ** 3 + 1 - om))
    return hubble_time * total * z / steps


def clean(value):
    return None if value in (None, "nan", "NaN", "None", "") else value


def from_lsst(tag, start, confirmed):
    alerts = post(LSST + "/tags", {"tag": tag, "n": 1000, "startdate": start,
                                   "columns": LSST_COLS})
    good = []
    for a in alerts:
        name, flux = clean(a.get("f:xm_tns_fullname")), a.get("r:psfFlux")
        if not name or not flux or flux <= 0:
            continue
        mag = ab_mag(flux)
        if mag > 23.5:
            continue
        z = clean(a.get("f:xm_tns_redshift"))
        if confirmed and z is None:
            continue
        good.append(dict(name=name, type=clean(a.get("f:xm_tns_type")),
                         redshift=float(z) if z is not None else None,
                         band=a.get("r:band"), mag=round(mag, 1),
                         mjd=a["r:midpointMjdTai"], survey="Rubin"))
    if not good:
        return []
    # confirmed SNe Ia: anything from the query window (3 nights), since they are
    # few; candidates: last night only
    last_night = max(g["mjd"] for g in good) - 0.7
    recent = good if confirmed else [g for g in good if g["mjd"] >= last_night]
    key = (lambda g: (g["redshift"], g["mag"])) if confirmed else (lambda g: g["mag"])
    best = {}
    for g in sorted(recent, key=key):  # one entry per supernova, best first
        best.setdefault(g["name"], g)
    return list(best.values())


def from_ztf(start):
    alerts = post(ZTF + "/latests", {"class": "SN candidate", "n": 200, "startdate": start})
    named = [a for a in alerts if clean(a.get("d:tns"))]
    if not named:
        return []
    best = min(named, key=lambda a: a["i:magpsf"])
    tns = post(ZTF + "/resolver", {"resolver": "tns", "name": best["i:objectId"], "reverse": True})
    name = next((t["d:fullname"] for t in tns if t["d:fullname"].startswith("SN")), None) or \
        (tns[0]["d:fullname"] if tns else best["i:objectId"])
    z = next((clean(t.get("d:redshift")) for t in tns if clean(t.get("d:redshift"))), None)
    return [dict(name=name, type=clean(best.get("d:tns")), redshift=float(z) if z else None,
                 band="gr"[best["i:fid"] - 1] if best["i:fid"] in (1, 2) else "",
                 mag=round(best["i:magpsf"], 1), mjd=best["i:jd"] - 2400000.5, survey="ZTF")]


REPEAT_DAYS = 30   # don't show the same supernova again within this many days
HISTORY_DAYS = 90


def load_history(path, today):
    """Supernovae shown recently, carried along inside transient.json."""
    try:
        prev = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return []
    history = prev.get("history") or ([{"name": prev["name"], "shown": prev["date"]}]
                                      if prev.get("name") and prev.get("date") else [])
    return [h for h in history
            if (today - dt.date.fromisoformat(h["shown"])).days <= HISTORY_DAYS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=ROOT / "data" / "transient.json")
    a = ap.parse_args()
    today = dt.datetime.now(dt.timezone.utc).date()
    history = load_history(a.out, today)
    shown = {h["name"] for h in history
             if (today - dt.date.fromisoformat(h["shown"])).days <= REPEAT_DAYS}
    start = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S")
    attempts = [
        ("Rubin confirmed SNe Ia", lambda: from_lsst("snia_in_tns", start, True)),
        ("Rubin SN candidates", lambda: from_lsst("most_likely_sn", start, False)),
        ("ZTF SN candidates", lambda: from_ztf(start)),
    ]
    chosen, repeat = None, None
    for label, fetch in attempts:
        try:
            candidates = fetch()
        except Exception as e:  # network trouble or an API change: try the next source
            print(f"  {label}: failed ({e})", file=sys.stderr)
            continue
        fresh = [c for c in candidates if c["name"] not in shown]
        print(f"  {label}: {len(candidates)} found, {len(fresh)} not shown in the last "
              f"{REPEAT_DAYS} days")
        if fresh:
            chosen = (label, fresh[0])
            break
        if candidates and not repeat:
            repeat = (label, candidates[0])
    chosen = chosen or repeat  # everything was shown recently: repeat the best one
    if not chosen:
        print("no supernova found; keeping the previous one (if any)")
        return
    label, sn = chosen
    seen = MJD0 + dt.timedelta(days=sn["mjd"])
    sn["date"] = seen.date().isoformat()
    if sn["redshift"]:
        sn["lookback_gyr"] = round(lookback_gyr(sn["redshift"]), 2)
    sn["broker"] = "Fink"
    sn["history"] = history + [{"name": sn["name"], "shown": today.isoformat()}]
    Path(a.out).write_text(json.dumps(sn, indent=2) + "\n")
    print(f"  picked {sn['name']} ({sn.get('type')}, z={sn.get('redshift')}, "
          f"{sn['band']}={sn['mag']}) from {label}, seen {sn['date']}")


if __name__ == "__main__":
    main()
