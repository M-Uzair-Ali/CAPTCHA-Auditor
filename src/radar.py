"""Cloudflare Radar client: share of HTTP requests that are likely automated vs likely
human over time (dashboard trend chart).

NOT verified against the live API from the development sandbox. The client tries the
documented bot-class time-series endpoint, then the v2 form of the same endpoint, accepts
either response layout, and returns the exact error text if all attempts fail.
Needs a free Cloudflare API token with Radar read access (Authorization: Bearer <token>).
"""
import pandas as pd
import requests

BASE = "https://api.cloudflare.com/client/v4"
ENDPOINTS = ["/radar/http/timeseries_groups/bot_class",
             "/radar/http/timeseries_groups/BOT_CLASS"]


def parse_bot_class(payload: dict) -> pd.DataFrame:
    """Turn a Radar response into columns timestamp, bot_pct, human_pct."""
    result = payload.get("result", payload)
    serie = result.get("serie_0")
    if serie is None:
        serie = next((v for k, v in result.items() if k.startswith("serie") and isinstance(v, dict)), None)
    if not serie or "timestamps" not in serie:
        raise ValueError("response has no time series ('serie_0' with 'timestamps')")
    keys = [k for k in serie if k != "timestamps"]
    bot_k = next((k for k in keys if "bot" in k.lower() or "automated" in k.lower()), None)
    hum_k = next((k for k in keys if "human" in k.lower()), None)
    if bot_k is None:
        raise ValueError(f"no bot series among keys {keys}")
    df = pd.DataFrame({"timestamp": pd.to_datetime(serie["timestamps"], utc=True),
                       "bot_pct": pd.to_numeric(pd.Series(serie[bot_k]), errors="coerce")})
    if hum_k:
        df["human_pct"] = pd.to_numeric(pd.Series(serie[hum_k]), errors="coerce")
    else:
        df["human_pct"] = 1 - df.bot_pct
    if df[["bot_pct", "human_pct"]].max().max() <= 1.0 + 1e-9:      # shares -> percent
        df[["bot_pct", "human_pct"]] *= 100
    return df.dropna(subset=["bot_pct"]).reset_index(drop=True)


def fetch_bot_class(token: str, days: int = 28, location: str = "", getter=requests.get):
    """Return (DataFrame | None, message)."""
    if not token:
        return None, "No Cloudflare API token provided."
    params = {"dateRange": f"{days}d", "aggInterval": "1d", "format": "json"}
    if location.strip():
        params["location"] = location.strip().upper()
    errors = []
    for path in ENDPOINTS:
        try:
            r = getter(BASE + path, params=params, timeout=20,
                       headers={"Authorization": f"Bearer {token}"})
        except requests.RequestException as e:
            errors.append(f"{path}: network error ({e.__class__.__name__})")
            continue
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200 or body.get("success") is False:
            msgs = "; ".join(str(e.get("message", e)) for e in body.get("errors", [])) or r.reason
            errors.append(f"{path}: HTTP {r.status_code} - {msgs}")
            continue
        try:
            return parse_bot_class(body), f"ok ({path})"
        except ValueError as e:
            errors.append(f"{path}: {e}")
    return None, " | ".join(errors)
