"""Preflight before a run or a build: configuration, TigerGraph connection (waking a suspended Savanna workspace) and model.

  python preflight.py [--no-wake] [--wait-s 300]

Exits 0 when TigerGraph answers a token request and the installed queries are reachable, 1 otherwise with a clear reason.
Waking needs TG_SECRET plus TG_WORKGROUP and TG_WORKSPACE (optional keys in .env); without them it only waits.
"""
import argparse
import os
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()
CONTROL = "https://api.tgcloud.io/controller/v4/v2"
REQUIRED = ("GEMINI_API_KEY", "GEMINI_CHAT_MODEL", "GEMINI_EMBED_MODEL", "TG_HOST", "TG_GRAPH", "PRICE_IN_PER_M", "PRICE_OUT_PER_M")


def missing_config():
    miss = [k for k in REQUIRED if not os.getenv(k)]
    if not (os.getenv("TG_SECRET") or (os.getenv("TG_USERNAME") and os.getenv("TG_PASSWORD"))):
        miss.append("TG_SECRET (or TG_USERNAME and TG_PASSWORD)")
    return miss


def is_up(host=None):
    try:
        r = requests.get(f"{(host or os.getenv('TG_HOST', '')).rstrip('/')}/restpp/echo", timeout=6)
        return r.ok and "Hello GSQL" in r.text
    except Exception:
        return False


def wake():
    key, wg, ws = os.getenv("TG_SECRET"), os.getenv("TG_WORKGROUP"), os.getenv("TG_WORKSPACE")
    if not (key and wg and ws):
        return "wake-up is not configured (TG_WORKGROUP / TG_WORKSPACE)"
    try:
        r = requests.post(f"{CONTROL}/workgroups/{wg}/workspaces/{ws}/resume", headers={"x-api-key": key}, timeout=20)
        return "resume requested" if r.ok else f"control plane returned {r.status_code}"
    except Exception as e:
        return f"wake call failed: {str(e)[:100]}"


def main(argv=None, sleep=time.sleep):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-wake", action="store_true")
    ap.add_argument("--wait-s", type=int, default=300)
    a = ap.parse_args(argv)
    miss = missing_config()
    if miss:
        print("preflight FAILED: missing in .env: " + ", ".join(miss), file=sys.stderr)
        return 1
    waited, woke = 0, False
    while not is_up():
        if not woke and not a.no_wake:
            print("TigerGraph is not answering:", wake())
            woke = True
        if waited >= a.wait_s:
            print(f"preflight FAILED: TigerGraph at {os.getenv('TG_HOST')} did not come up within {a.wait_s}s", file=sys.stderr)
            return 1
        sleep(10)
        waited += 10
        print(f"waiting for TigerGraph ({waited}s)")
    try:
        import tg
        tg._bearer()
        tg.vertices("Sport", limit=1)
    except Exception as e:
        print(f"preflight FAILED: TigerGraph is up but graph {os.getenv('TG_GRAPH')} is not usable ({str(e)[:200]})", file=sys.stderr)
        return 1
    print(f"preflight OK: TigerGraph graph {os.getenv('TG_GRAPH')} reachable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
