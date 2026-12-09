"""Thin TigerGraph client: GSQL statements + RESTPP upserts/reads over HTTPS (basic auth)."""
import os
import time
from urllib.parse import quote

import requests
from dotenv import load_dotenv

import trace_ctx

load_dotenv()
HOST = os.getenv("TG_HOST", "").rstrip("/")
GRAPH = os.getenv("TG_GRAPH", "OlympicsGraph")
SECRET = os.getenv("TG_SECRET", "")  # Savanna database secret; preferred over username/password
AUTH = None if SECRET else (os.getenv("TG_USERNAME"), os.getenv("TG_PASSWORD"))
_S = requests.Session()
_S.auth = AUTH
_token = {"value": None}


def _bearer():
    """All calls use a bearer token. Token is requested once per process, from the database secret if set."""
    if not _token["value"]:
        body = {"secret": SECRET, "lifetime": "86400"} if SECRET else {"graph": GRAPH, "lifetime": "86400"}
        r = requests.post(f"{HOST}/gsql/v1/tokens", json=body, auth=AUTH, timeout=30)
        r.raise_for_status()
        _token["value"] = r.json()["token"]
    return {"Authorization": f"Bearer {_token['value']}"}


def _rest(method: str, path: str, **kw):
    """Call a /restpp endpoint with bearer auth (explicit header overrides the session's basic auth)."""
    r = requests.request(method, f"{HOST}/restpp{path}", headers=_bearer(), timeout=kw.pop("timeout", 120), **kw)
    if r.status_code in (401, 403) and "REST-10016" in r.text or r.status_code == 401:
        _token["value"] = None
        r = requests.request(method, f"{HOST}/restpp{path}", headers=_bearer(), timeout=120, **kw)
    return r


def _category(e: Exception) -> str:
    r = getattr(e, "response", None)
    if r is not None:
        return f"HTTP {r.status_code}"
    return type(e).__name__


def _transient(e: Exception) -> bool:
    r = getattr(e, "response", None)
    if r is not None:
        return r.status_code in (408, 429, 500, 502, 503, 504)
    return isinstance(e, (requests.ConnectionError, requests.Timeout))


RETRY_WAIT_S = 1.5


def _logged(query: str, fn, params: dict | None = None, attempts: int = 2):
    """Run one TigerGraph call; while a question is being answered, record every attempt (also failed ones, with the
    error category and the retry wait) in the trace and the query log. A transient failure is retried once."""
    for n in range(attempts):
        ts, t = trace_ctx._now(), time.perf_counter()
        try:
            out = fn()
        except Exception as e:
            ms = round((time.perf_counter() - t) * 1000)
            retry = n + 1 < attempts and _transient(e)
            trace_ctx.note_tg(query, 0, ms, ts, params, error=f"{_category(e)}: {str(e)[:150]}",
                              retry_wait_ms=round(RETRY_WAIT_S * 1000) if retry else None)
            if not retry:
                raise
            time.sleep(RETRY_WAIT_S)
            continue
        rows = len(out) if isinstance(out, list) else 1
        trace_ctx.note_tg(query, rows, round((time.perf_counter() - t) * 1000), ts, params)
        return out


def gsql(statements: str, timeout: int = 300) -> str:
    r = _S.post(f"{HOST}/gsql/v1/statements", data=statements.encode("utf-8"),
                headers={"Content-Type": "text/plain", **_bearer()}, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"GSQL {r.status_code}: {r.text[:500]}")
    return r.text


def upsert(vertices: dict | None = None, edges: dict | None = None, retries: int = 3):
    """vertices: {vtype: {id: {attr: value}}}; edges: {src_type: {src_id: {etype: {tgt_type: {tgt_id: {attrs}}}}}}"""
    payload = {}
    if vertices:
        payload["vertices"] = {t: {i: {k: {"value": v} for k, v in a.items()} for i, a in d.items()}
                               for t, d in vertices.items()}
    if edges:
        payload["edges"] = {
            st: {sid: {et: {tt: {tid: {k: {"value": v} for k, v in a.items()} for tid, a in tg.items()}
                             for tt, tg in te.items()} for et, te in ed.items()} for sid, ed in sd.items()}
            for st, sd in edges.items()}
    for attempt in range(retries):
        r = _rest("POST", f"/graph/{GRAPH}", json=payload)
        if r.status_code == 200 and not r.json().get("error"):
            return r.json()
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"upsert failed {r.status_code}: {r.text[:500]}")


def vertices(vtype: str, vid: str | None = None, filter: str | None = None, limit: int | None = None,
             select: str | None = None, sort: str | None = None):
    path = f"/graph/{GRAPH}/vertices/{vtype}" + (f"/{vid}" if vid else "")
    params = {k: v for k, v in dict(filter=filter, limit=limit, select=select, sort=sort).items() if v}

    def call():
        r = _rest("GET", path, params=params)
        if vid and r.status_code in (200, 400, 404):
            try:
                if r.json().get("error"):
                    return []  # no such vertex
            except ValueError:
                pass
        r.raise_for_status()
        return r.json().get("results", [])
    return _logged(_q("GET", path, params), call, {"vertex_type": vtype, "vid": vid, **params})


def edges(vtype: str, vid: str, etype: str, target_type: str | None = None, filter: str | None = None):
    path = f"/graph/{GRAPH}/edges/{vtype}/{vid}/{etype}" + (f"/{target_type}" if target_type else "")
    params = {"filter": filter} if filter else None

    def call():
        r = _rest("GET", path, params=params)
        r.raise_for_status()
        return r.json().get("results", [])
    return _logged(_q("GET", path, params), call, {"edge_type": etype, "from": f"{vtype}/{vid}", **(params or {})})


def run_query(query_name: str, body: dict | None = None, **params):
    """Run an installed GSQL query. Scalar parameters go in the URL; list parameters (e.g. a query vector) go in `body` (POST)."""
    path = f"/query/{GRAPH}/{query_name}"

    def call():
        # TigerGraph does not decode '+' as a space in query strings, so encode with %20 ourselves
        qs = "&".join(f"{k}={quote(str(v), safe='')}" for k, v in params.items() if v is not None)
        full = path + ("?" + qs if qs else "")
        r = _rest("POST", full, json=body) if body is not None else _rest("GET", full)
        r.raise_for_status()
        j = r.json()
        if j.get("error"):
            raise RuntimeError(f"query {query_name}: {j.get('message', '')[:300]}")
        return j.get("results", [])
    shown = {**params, **({k: (f"<{len(v)} values>" if isinstance(v, list) else v) for k, v in body.items()} if body else {})}
    return _logged(_q("POST" if body is not None else "GET", path, shown), call, {"installed_query": query_name, **shown})


def vector_status(vtype: str = "Chunk", attr: str = "emb") -> str:
    """Index status of a vector attribute ('Ready_for_query' when searchable). Not part of any answer trace."""
    r = _rest("GET", f"/vector/status/{GRAPH}/{vtype}/{attr}")
    r.raise_for_status()
    return r.json().get("status", "unknown")


def _q(method, path, params):
    """Readable query string for the trace and the query log."""
    qs = "&".join(f"{k}={v}" for k, v in (params or {}).items())
    return f"{method} /restpp{path}" + (f"?{qs}" if qs else "")
