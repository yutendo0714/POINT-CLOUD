"""KITTI-360 raw Velodyne scans (2026-12-15, ADR-0018: an independent dataset for the final confirmation only; same
sensor as KITTI, the Velodyne HDL-64E, other drives and another year).

The site requires a registered account: the script logs in with the credentials in the git-ignored `.env`
(KITTI360_EMAIL, KITTI360_PASSWORD; never printed or logged), reads the download page as that user, takes the
official Velodyne download script from it, and downloads only the drives asked for into /dpl/kitti360 (the repo links
it as data/kitti360). Delete `.env` once the download is done.

  python scripts/data/download_kitti360.py --list                 # log in, show the drives of the official script
  python scripts/data/download_kitti360.py --drives 0003 0007     # download those drives' raw scans
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://www.cvlibs.net/datasets/kitti-360/"
DEST = Path("/dpl/kitti360")


def read_env() -> dict:
    env = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def login() -> requests.Session:
    env = read_env()
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (research dataset download)"
    s.get(BASE + "user_login.php", timeout=60)
    r = s.post(BASE + "user_login_check.php", timeout=60,
               data={"email": env["KITTI360_EMAIL"], "password": env["KITTI360_PASSWORD"], "submit": "Login"})
    text = r.text.lower()
    bad = [w for w in ("wrong", "incorrect", "invalid", "not activated", "not been activated", "failed") if w in text]
    if bad:
        sys.exit(f"login failed (the page says: {', '.join(bad)}; status {r.status_code})")
    page = s.get(BASE + "download.php", timeout=60)
    if "user_logout.php" not in page.text:
        sys.exit("login not confirmed (no logout link on the download page)")
    s.download_page = page.text
    return s


def velodyne_script(s: requests.Session) -> tuple[str, str]:
    m = re.search(r'href="([^"]*download_3d_velodyne\.zip)"', s.download_page)
    if not m:
        sys.exit("no Velodyne download script on the download page")
    url = m.group(1)
    z = zipfile.ZipFile(io.BytesIO(s.get(url, timeout=120).content))
    name = next(n for n in z.namelist() if n.endswith(".sh"))
    return url, z.read(name).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--drives", nargs="*", default=[], help="drive numbers, e.g. 0003 0007")
    ap.add_argument("--timestamps", action="store_true", help="also the Velodyne timestamps (all drives, small)")
    a = ap.parse_args()
    s = login()
    print("logged in")
    url, script = velodyne_script(s)
    print(f"official script: {url.split('/')[-1]} ({len(script.splitlines())} lines)")
    drives = sorted(set(re.findall(r"(2013_05_28_drive_\d{4}_sync)", script)))
    m = re.search(r"wget (https?://\S+?)/\$\{zip_file\}", script)
    if not m:
        sys.exit("no download URL pattern in the official script")
    base_url = m.group(1)                       # the script downloads <base>/<drive>_velodyne.zip per drive
    print("drives in the script:", " ".join(d[17:21] for d in drives))
    if a.list:
        print("\n".join(l for l in script.splitlines() if "http" in l or "zip_file=" in l))
        return
    zips = []
    for dnum in a.drives:
        drive = f"2013_05_28_drive_{dnum}_sync"
        if drive not in drives:
            sys.exit(f"{drive} is not in the official script")
        zips.append(f"{drive}_velodyne.zip")
    if a.timestamps:
        zips.append("data_timestamps_velodyne.zip")
    (DEST / "data_3d_raw").mkdir(parents=True, exist_ok=True)
    for zname in zips:
        out = DEST / zname
        print("get", zname, flush=True)
        with requests.get(f"{base_url}/{zname}", stream=True, timeout=600) as r:
            r.raise_for_status()
            tmp = out.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
            tmp.rename(out)
        print("unzip", zname, flush=True)
        with zipfile.ZipFile(out) as z:                # as the official script: unzip -d data_3d_raw, then rm
            z.extractall(DEST / "data_3d_raw")
        out.unlink()
    print("done")


if __name__ == "__main__":
    main()
