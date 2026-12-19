#!/usr/bin/env python3
"""Collect the data behind the galaxy-cluster banner -> data/repos.json.

1. Lists your public repos (GitHub REST API).
2. Finds public repos owned by others that you committed to or opened PRs on
   (GitHub GraphQL contributions), plus any listed under `extra_repos` in
   cluster.yml. A fork of yours is dropped when its upstream is already in the
   list, so a contribution is only drawn once.
3. Shallow-clones each repo (history only, no file contents up front) and
   reads your commits from `git log`, matching the `author_patterns` in
   cluster.yml. Using git rather than the API means commits made from
   machines whose email isn't linked to your account (e.g. an HPC login
   node) still count.

Runs in GitHub Actions with the built-in GITHUB_TOKEN; works without a token
too (lower API rate limit, no GraphQL contributions).

Usage: python scripts/fetch_repos.py [--repos owner/name,owner/name]
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.github.com"
TOKEN = os.environ.get("GITHUB_TOKEN", "")


def api(path, body=None):
    req = urllib.request.Request(
        API + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Accept": "application/vnd.github+json",
                 "User-Agent": "galaxy-cluster-banner",
                 **({"Authorization": f"Bearer {TOKEN}"} if TOKEN else {})},
        method="POST" if body is not None else "GET",
    )
    for attempt in range(5):  # retry GitHub's occasional 5xx / rate-limit hiccups
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or attempt == 4:
                raise
        except urllib.error.URLError:
            if attempt == 4:
                raise
        time.sleep(5 * 2 ** attempt)


def owned_repos(user):
    repos, page = [], 1
    while True:
        batch = api(f"/users/{user}/repos?type=owner&per_page=100&page={page}")
        repos += batch
        if len(batch) < 100:
            return repos
        page += 1


REPO_FIELDS = "nameWithOwner isPrivate isFork primaryLanguage { name }"
CONTRIB_QUERY = """
query($login: String!, $from: DateTime!, $to: DateTime!) {
  user(login: $login) {
    contributionsCollection(from: $from, to: $to) {
      commitContributionsByRepository(maxRepositories: 100) { repository { %s } }
      pullRequestContributionsByRepository(maxRepositories: 100) { repository { %s } }
    }
  }
}""" % (REPO_FIELDS, REPO_FIELDS)


def contributed_repos(user):
    """Public repos owned by others that the user contributed to, by year."""
    if not TOKEN:
        print("  no GITHUB_TOKEN: skipping contribution search", file=sys.stderr)
        return {}
    created = api("/graphql", {"query": "query($l:String!){user(login:$l){createdAt}}",
                               "variables": {"l": user}})["data"]["user"]["createdAt"]
    start = dt.datetime.fromisoformat(created.replace("Z", "+00:00"))
    now = dt.datetime.now(dt.timezone.utc)
    found = {}
    while start < now:
        end = min(start + dt.timedelta(days=365), now)
        res = api("/graphql", {"query": CONTRIB_QUERY, "variables": {
            "login": user, "from": start.isoformat(), "to": end.isoformat()}})
        cc = res["data"]["user"]["contributionsCollection"]
        for key in ("commitContributionsByRepository", "pullRequestContributionsByRepository"):
            for item in cc[key]:
                r = item["repository"]
                owner = r["nameWithOwner"].split("/")[0]
                if r["isPrivate"] or owner.lower() == user.lower():
                    continue
                found[r["nameWithOwner"]] = (r.get("primaryLanguage") or {}).get("name")
        start = end
    return found


def git_stats(full_name, patterns, workdir):
    """Your commit count, lines added and first/last commit dates in a repo."""
    dest = Path(workdir) / full_name.replace("/", "__")
    url = f"https://github.com/{full_name}.git"
    subprocess.run(["git", "clone", "--quiet", "--filter=blob:limit=512k", "--no-checkout",
                    url, str(dest)], check=True, timeout=900)
    authors = [f"--author={p}" for p in patterns]
    log = subprocess.run(
        ["git", "-C", str(dest), "log", "--regexp-ignore-case", *authors,
         "--format=@%H %as", "--shortstat"],
        check=True, capture_output=True, text=True, timeout=900).stdout
    dates, additions = [], 0
    for line in log.splitlines():
        if line.startswith("@"):
            dates.append(line.split()[1])
        else:
            m = re.search(r"(\d+) insertion", line)
            additions += int(m.group(1)) if m else 0
    if not dates:
        return None
    return {"commits": len(dates), "additions": additions,
            "first": min(dates), "last": max(dates)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=ROOT / "cluster.yml")
    ap.add_argument("--out", default=ROOT / "data" / "repos.json")
    ap.add_argument("--repos", help="comma-separated owner/name list (skips API discovery)")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text()) or {}
    user = cfg.get("user") or os.environ.get("GITHUB_REPOSITORY_OWNER")
    patterns = cfg.get("author_patterns") or [user]
    exclude = {e.lower() for e in (cfg.get("exclude") or [])}

    candidates = {}  # full_name -> {"language": .., "fork": ..}
    if a.repos:
        for full in a.repos.split(","):
            candidates[full.strip()] = {"language": None, "fork": False}
    else:
        print("listing your repos ...")
        forks_of = {}
        for r in owned_repos(user):
            candidates[r["full_name"]] = {"language": r.get("language"), "fork": r["fork"]}
            if r["fork"]:
                parent = api(f"/repos/{r['full_name']}").get("parent", {}).get("full_name")
                if parent:
                    forks_of[r["full_name"]] = parent
        if cfg.get("include_contributions", True):
            print("searching contributions to other repos ...")
            try:
                for full, lang in contributed_repos(user).items():
                    candidates.setdefault(full, {"language": lang, "fork": False})
            except (urllib.error.URLError, KeyError, TypeError) as e:
                print(f"  contribution search failed ({e}); using extra_repos only",
                      file=sys.stderr)
        for full in cfg.get("extra_repos") or []:
            if full not in candidates:
                try:
                    lang = api(f"/repos/{full}").get("language")
                except urllib.error.URLError:
                    lang = None
                candidates[full] = {"language": lang, "fork": False}
        for fork, parent in forks_of.items():
            if parent in candidates:
                del candidates[fork]

    repos = []
    with tempfile.TemporaryDirectory() as tmp:
        for full, meta in sorted(candidates.items()):
            owner, name = full.split("/")
            if name.lower() in exclude or full.lower() in exclude:
                continue
            try:
                stats = git_stats(full, patterns, tmp)
            except (subprocess.SubprocessError, OSError) as e:
                print(f"  {full}: skipped ({e})", file=sys.stderr)
                continue
            if not stats:
                print(f"  {full}: no commits by you, skipped")
                continue
            repos.append({"name": name, "owner": owner, "language": meta["language"],
                          "fork": meta["fork"], **stats})
            print(f"  {full}: {stats['commits']} commits, +{stats['additions']}")

    if not repos:
        sys.exit("no repos found; leaving existing data untouched")
    out = {"user": user, "generated": dt.datetime.now(dt.timezone.utc).date().isoformat(),
           "repos": repos}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {len(repos)} repos to {a.out}")


if __name__ == "__main__":
    main()
