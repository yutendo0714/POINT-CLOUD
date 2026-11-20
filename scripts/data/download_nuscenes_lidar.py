"""Download the nuScenes v1.0 LiDAR data (metadata + "Lidar blobs only" archives) with the user's account.

Login/download flow = the one of www.nuscenes.org (read from its JS bundle, 2026-11-20):
  AWS Cognito InitiateAuth (USER_PASSWORD_AUTH, user pool us-east-1_G55ePzusp, app client
  7fq5jvs5ffs1c50hd3toobb3b9) -> IdToken
  GET https://o9k5xn5546.execute-api.us-east-1.amazonaws.com/v1/archives/<file_path>?region=<r>&project=nuScenes
      with "Authorization: Bearer <IdToken>"  -> time-limited download URL

Security: credentials are read from .env (EMAIL, PASSWORD) inside this process only and sent only to the
Cognito endpoint above. Credentials, tokens and signed URLs are never printed, logged or put on a command
line (aria2c reads the URL from stdin; its output is redacted).

  python scripts/data/download_nuscenes_lidar.py [--env .env] [--root /dpl/nuscenes] [--no-test]
Result: <root>/raw/*.tgz, <root>/v1.0-trainval/{v1.0-trainval/*.json, samples/LIDAR_TOP, sweeps/LIDAR_TOP},
        <root>/v1.0-test/... ; license CC BY-NC-SA 4.0 (non-commercial).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
COGNITO = "https://cognito-idp.us-east-1.amazonaws.com/"
CLIENT_IDS = ["7fq5jvs5ffs1c50hd3toobb3b9", "4e5evss96ki6rjqbq0dc7c52rs"]  # site configs 0.0.43 / 0.0.1
API = "https://o9k5xn5546.execute-api.us-east-1.amazonaws.com/v1"
ARCHIVES = {  # file_path -> length in bytes (from the site's archive list)
    "v1.0/v1.0-trainval_meta.tgz": 461179800,
    "v1.0/v1.0-trainval01_blobs_lidar.tgz": 13741619562,
    "v1.0/v1.0-trainval02_blobs_lidar.tgz": 13379522471,
    "v1.0/v1.0-trainval03_blobs_lidar.tgz": 13035733316,
    "v1.0/v1.0-trainval04_blobs_lidar.tgz": 14017897372,
    "v1.0/v1.0-trainval05_blobs_lidar.tgz": 13096946970,
    "v1.0/v1.0-trainval06_blobs_lidar.tgz": 12808033106,
    "v1.0/v1.0-trainval07_blobs_lidar.tgz": 13247079845,
    "v1.0/v1.0-trainval08_blobs_lidar.tgz": 13308065976,
    "v1.0/v1.0-trainval09_blobs_lidar.tgz": 13981679870,
    "v1.0/v1.0-trainval10_blobs_lidar.tgz": 14198165171,
    "v1.0/v1.0-test_meta.tgz": 70746508,
    "v1.0/v1.0-test_blobs_lidar.tgz": 24114145886,
}
REDACT = re.compile(r"https?://\S+")


def log(msg: str) -> None:
    print(f"[nuscenes] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def read_env(path: Path) -> dict:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def login(email: str, password: str) -> str:
    last = None
    for cid in CLIENT_IDS:
        r = requests.post(COGNITO, timeout=30, headers={
            "Content-Type": "application/x-amz-json-1.1",
            "X-Amz-Target": "AWSCognitoIdentityProviderService.InitiateAuth"},
            data=json.dumps({"AuthFlow": "USER_PASSWORD_AUTH", "ClientId": cid,
                             "AuthParameters": {"USERNAME": email, "PASSWORD": password}}))
        if r.ok and "AuthenticationResult" in r.json():
            return r.json()["AuthenticationResult"]["IdToken"]
        last = r.json().get("__type", r.status_code) if r.headers.get("content-type", "").startswith("application") else r.status_code
        if r.ok and "ChallengeName" in r.json():
            raise SystemExit(f"login needs an extra step on the website ({r.json()['ChallengeName']})")
    raise SystemExit(f"login failed ({last}); check EMAIL/PASSWORD in .env")


def signed_url(token: str, file_path: str, region: str) -> str:
    r = requests.get(f"{API}/archives/{file_path}", params={"region": region, "project": "nuScenes"},
                     headers={"Authorization": f"Bearer {token}"}, timeout=60)
    r.raise_for_status()
    try:
        data = r.json()
    except ValueError:
        data = r.text.strip()
    url = data.get("url") if isinstance(data, dict) else data
    if not isinstance(url, str) or not url.startswith("http"):
        raise RuntimeError(f"unexpected archive response for {file_path} (keys: {list(data) if isinstance(data, dict) else type(data)})")
    return url


def remote_size(url: str) -> int | None:
    try:
        r = requests.head(url, allow_redirects=True, timeout=30)
        return int(r.headers["Content-Length"]) if r.ok and "Content-Length" in r.headers else None
    except Exception:  # noqa: BLE001
        return None


def regions(token: str) -> list[str]:
    try:
        r = requests.get(f"{API}/regions", headers={"Authorization": f"Bearer {token}"}, timeout=30)
        r.raise_for_status()
        d = r.json()
        vals = d if isinstance(d, list) else d.get("regions", d)
        ids = [v.get("id", v.get("value")) if isinstance(v, dict) else str(v) for v in vals]
        ids = [i for i in ids if i]
        return sorted(ids, key=lambda i: i != "asia")  # prefer the Asia mirror (machine is in Japan)
    except Exception:  # noqa: BLE001 - fall back to the two regions the site offers
        return ["asia", "us"]


def aria2(url: str, out_dir: Path, name: str) -> int:
    cmd = ["aria2c", "-x", "16", "-s", "16", "-k", "64M", "-c", "--file-allocation=none",
           "--auto-file-renaming=false", "--allow-overwrite=true", "--summary-interval=120",
           "--console-log-level=error", "-d", str(out_dir), "-o", name, "-i", "-"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    p.stdin.write(url + "\n")
    p.stdin.close()
    for line in p.stdout:  # progress lines, with any URL redacted
        line = REDACT.sub("<url>", line.rstrip())
        if line:
            print("   " + line, flush=True)
    return p.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=str(ROOT / ".env"))
    ap.add_argument("--root", default=os.environ.get("PCC_DATA_ROOT", "/dpl") + "/nuscenes")
    ap.add_argument("--no-test", action="store_true", help="skip the test split")
    ap.add_argument("--region", default=None)
    args = ap.parse_args()

    env = read_env(Path(args.env))
    email, password = env.get("EMAIL"), env.get("PASSWORD")
    if not email or not password:
        raise SystemExit("EMAIL / PASSWORD missing in .env")
    root = Path(args.root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    token = login(email, password)
    log("logged in")
    region = args.region or (regions(token) or ["asia"])[0]
    log(f"region: {region}")

    for fp, listed in ARCHIVES.items():
        if args.no_test and "-test" in fp:
            continue
        name = Path(fp).name
        out = raw / name
        split = "v1.0-test" if "-test" in name else "v1.0-trainval"
        dest = root / split
        done = dest / f".extracted_{name[:-4]}"
        if done.exists():
            log(f"{name}: already extracted")
            continue
        ok = False
        for attempt in range(1, 6):
            token = login(email, password)  # fresh token + fresh URL for every (re)try
            url = signed_url(token, fp, region)
            # the archive list on the website can be stale -> the server's Content-Length is authoritative
            size = remote_size(url) or listed
            if size != listed and attempt == 1:
                log(f"{name}: server size {size} differs from the website list ({listed}); using the server size")
            if out.exists() and out.stat().st_size == size and not Path(str(out) + ".aria2").exists():
                ok = True
                break
            log(f"{name}: downloading ({size / 1e9:.2f} GB), attempt {attempt}")
            code = aria2(url, raw, name)
            if code == 0 and out.exists() and out.stat().st_size == size:
                ok = True
                break
            log(f"{name}: aria2c exit {code}, retrying")
            time.sleep(30)
        if not ok:
            raise SystemExit(f"{name}: download failed after retries")
        log(f"{name}: size OK, extracting -> {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", str(out), "-C", str(dest)], check=True)
        done.touch()
    for split in ("v1.0-trainval", "v1.0-test"):
        for kind in ("samples", "sweeps"):
            d = root / split / kind / "LIDAR_TOP"
            if d.exists():
                log(f"{split} {kind}/LIDAR_TOP: {sum(1 for _ in d.glob('*.pcd.bin'))} scans")
    log("all done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
