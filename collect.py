#!/usr/bin/env python3
"""Collect permissively licensed GitHub repositories for Blueprint."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

TOPICS = [
    "image-classification", "object-detection", "semantic-segmentation",
    "text-classification", "named-entity-recognition", "text-generation",
    "time-series-forecasting", "recommender-system", "anomaly-detection", "regression",
]
LICENSE_IDS = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "bsd-4-clause"}
SEED = 42


def request_with_retry(session: requests.Session, url: str, headers: dict, params: dict | None = None, attempts: int = 5):
    for attempt in range(attempts):
        try:
            response = session.get(url, headers=headers, params=params, timeout=30)
            if response.status_code in (403, 429):
                retry = int(response.headers.get("Retry-After", 2 ** attempt * 10))
                print(f"Rate limited; retrying in {retry}s")
                time.sleep(retry)
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            if attempt == attempts - 1:
                raise
            print(f"Network error: {exc}; retrying")
            time.sleep(2 ** attempt)
    raise RuntimeError("request failed")


def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    done.add(json.loads(line).get("repo", ""))
    return done


def main() -> None:
    load_dotenv()
    token = os.getenv("GITHUB_TOKEN", "")
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    out_dir = Path("data/raw"); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "repos.jsonl"
    done = load_done(out_path)
    session = requests.Session()

    with out_path.open("a", encoding="utf-8") as out:
        for topic in TOPICS:
            query = f"{topic} language:Python stars:>15"
            response = request_with_retry(session, "https://api.github.com/search/repositories", headers,
                                          {"q": query, "sort": "stars", "order": "desc", "per_page": 60})
            repos = response.json().get("items", [])
            for repo in repos:
                full_name = repo["full_name"]
                if full_name in done:
                    continue
                license_info = repo.get("license") or {}
                license_id = (license_info.get("spdx_id") or "").lower()
                if license_id not in LICENSE_IDS:
                    continue

                readme = ""
                try:
                    r = request_with_retry(session, f"https://api.github.com/repos/{full_name}/readme", headers,
                                           {"ref": repo["default_branch"]})
                    readme = r.json().get("download_url")
                    if readme:
                        rr = request_with_retry(session, readme, {}, None)
                        readme = rr.text
                except requests.RequestException:
                    readme = ""

                scripts: list[dict] = []
                try:
                    tree = request_with_retry(session, f"https://api.github.com/repos/{full_name}/git/trees/{repo['default_branch']}",
                                              headers, {"recursive": "1"}).json()
                    paths = [x["path"] for x in tree.get("tree", []) if x["path"].endswith(".py")][:20]
                    for path in paths:
                        if len(scripts) >= 3:
                            break
                        rr = request_with_retry(session, f"https://raw.githubusercontent.com/{full_name}/{repo['default_branch']}/{path}", {}, None)
                        scripts.append({"path": path, "text": rr.text})
                except requests.RequestException:
                    scripts = []

                row = {"repo": full_name, "topic": topic, "stars": repo.get("stargazers_count", 0),
                       "license": license_id, "readme": readme, "scripts": scripts}
                out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
                done.add(full_name)
                print(full_name, topic)


if __name__ == "__main__":
    main()
