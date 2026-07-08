"""
Container ship ETA predictor — Europe -> India POC.

Models one voyage (Rotterdam -> JNPT) as a route graph of lat/lon nodes,
pulls live wave/wind data per leg from Open-Meteo, applies a simple
weather speed-penalty curve and a static port-congestion wait table,
and rolls it all up into a predicted ETA.

This is a POC for a manager review, not a production system. Every place
that's a simplification is called out with a "PRODUCTION:" comment
describing what real infrastructure would replace it.

Dependency: requests (stdlib otherwise).
"""

import json
import math
from datetime import datetime, timedelta, timezone

import requests

# ---------------------------------------------------------------------------
# 1. Route graph — add/remove nodes here to reconfigure the voyage.
#    PRODUCTION: node positions would come from a live AIS feed
#    (MarineTraffic / VesselFinder API) instead of a static list, and the
#    route itself could be dynamically re-planned around live no-go zones.
# ---------------------------------------------------------------------------
ROUTE = [
    {"name": "Rotterdam",             "country": "NL",       "lat": 51.9244, "lon": 4.4777},
    {"name": "Strait of Gibraltar",   "country": "waypoint", "lat": 35.9500, "lon": -5.6000},
    {"name": "Port Said",             "country": "EG",       "lat": 31.2653, "lon": 32.3019},
    {"name": "Suez",                  "country": "EG",       "lat": 29.9668, "lon": 32.5498},
    {"name": "Jeddah",                "country": "SA",       "lat": 21.5433, "lon": 39.1728},
    {"name": "Nhava Sheva / JNPT",    "country": "IN",       "lat": 18.9490, "lon": 72.9525},
]

# Per-leg correction factor applied to the great-circle distance to
# approximate real shipping-lane routing (coastal hugging, canal winding,
# traffic separation schemes) since a straight line is consistently too
# short. Keyed by (from_name, to_name); falls back to DEFAULT_LEG_CORRECTION
# for any leg not listed here (e.g. after adding a new node).
LEG_CORRECTIONS = {
    ("Rotterdam", "Strait of Gibraltar"): 1.06,
    ("Strait of Gibraltar", "Port Said"): 1.03,
    ("Port Said", "Suez"): 1.15,
    ("Suez", "Jeddah"): 1.05,
    ("Jeddah", "Nhava Sheva / JNPT"): 1.08,
}
DEFAULT_LEG_CORRECTION = 1.08

# Port/canal congestion wait, in hours, applied when the ship ARRIVES at a
# node (except Rotterdam, which is the origin — see below). Static defaults
# for this POC.
# PRODUCTION: replace with the MarineTraffic Port Congestion API or AIS
# anchorage-dwell-time analytics (median time vessels spend at anchor before
# berthing, refreshed live) instead of these fixed numbers.
CONGESTION_HOURS = {
    "Rotterdam": 6.0,                # pre-departure: berth clearance / paperwork
    "Strait of Gibraltar": 0.0,      # waypoint only, no port call
    "Port Said": 18.0,               # Suez northbound convoy queue
    "Suez": 12.0,                    # canal transit overhead (convoy-paced, not free sailing)
    "Jeddah": 0.0,                   # waypoint only in this POC, no port call modeled
    "Nhava Sheva / JNPT": 10.0,      # anchorage wait before berth
}

BASE_SPEED_KN = 16.0  # nominal laden container-ship speed
# PRODUCTION: this would be a vessel-specific speed-loss curve (or a small
# ML model trained on that vessel's noon-report history) instead of one
# constant applied uniformly to every leg.

EARTH_RADIUS_NM = 3440.065  # Earth radius in nautical miles

# ---------------------------------------------------------------------------
# 2. Weather -> speed penalty
# ---------------------------------------------------------------------------
FALLBACK_WAVE_M = 1.2   # typical open-ocean significant wave height
FALLBACK_WIND_KN = 14.0  # typical moderate breeze
WEATHER_TIMEOUT_S = 10


def haversine_nm(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points, in nautical miles."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return EARTH_RADIUS_NM * c


def _closest_hour_index(iso_times):
    """Index of the hourly timestamp closest to right now (UTC)."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    now_str = now.strftime("%Y-%m-%dT%H:00")
    if now_str in iso_times:
        return iso_times.index(now_str)
    return 0  # fall back to the first forecast hour


def fetch_wave_height_m(lat, lon):
    """Significant wave height (m) at (lat, lon) from Open-Meteo Marine API.
    Returns (value, used_fallback)."""
    try:
        resp = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={"latitude": lat, "longitude": lon, "hourly": "wave_height", "timezone": "UTC"},
            timeout=WEATHER_TIMEOUT_S,
        )
        resp.raise_for_status()
        hourly = resp.json()["hourly"]
        idx = _closest_hour_index(hourly["time"])
        val = hourly["wave_height"][idx]
        if val is None:
            # Marine API has no data here (e.g. inland canal water) — fall back.
            return FALLBACK_WAVE_M, True
        return float(val), False
    except Exception:
        return FALLBACK_WAVE_M, True


def fetch_wind_speed_kn(lat, lon):
    """10m wind speed (knots) at (lat, lon) from Open-Meteo Forecast API.
    Returns (value, used_fallback)."""
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "wind_speed_10m",
                "wind_speed_unit": "kn",
                "timezone": "UTC",
            },
            timeout=WEATHER_TIMEOUT_S,
        )
        resp.raise_for_status()
        hourly = resp.json()["hourly"]
        idx = _closest_hour_index(hourly["time"])
        val = hourly["wind_speed_10m"][idx]
        if val is None:
            return FALLBACK_WIND_KN, True
        return float(val), False
    except Exception:
        return FALLBACK_WIND_KN, True


def weather_speed_factor(wave_m, wind_kn):
    """Multiplier applied to base speed based on sea state and wind."""
    if wave_m < 1.0:
        factor = 1.00
    elif wave_m < 2.0:
        factor = 0.95
    elif wave_m < 3.0:
        factor = 0.87
    elif wave_m < 4.5:
        factor = 0.75
    else:
        factor = 0.60

    if wind_kn > 25.0:
        factor *= 0.93  # extra penalty for strong wind on top of sea state

    return round(factor, 4)


def midpoint(lat1, lon1, lat2, lon2):
    """Simple average midpoint for sampling weather along a leg.
    PRODUCTION: for long legs a proper great-circle midpoint (or several
    sample points along the leg) would be more accurate; a flat average is
    a fine approximation for legs this length in a POC."""
    return (lat1 + lat2) / 2.0, (lon1 + lon2) / 2.0


# ---------------------------------------------------------------------------
# 3. Build the voyage
# ---------------------------------------------------------------------------
def build_voyage(route, departure_time_utc):
    legs = []
    current_time = departure_time_utc + timedelta(hours=CONGESTION_HOURS.get(route[0]["name"], 0.0))
    total_distance_nm = 0.0

    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        correction = LEG_CORRECTIONS.get((a["name"], b["name"]), DEFAULT_LEG_CORRECTION)
        raw_nm = haversine_nm(a["lat"], a["lon"], b["lat"], b["lon"])
        distance_nm = raw_nm * correction

        mid_lat, mid_lon = midpoint(a["lat"], a["lon"], b["lat"], b["lon"])
        wave_m, wave_fallback = fetch_wave_height_m(mid_lat, mid_lon)
        wind_kn, wind_fallback = fetch_wind_speed_kn(mid_lat, mid_lon)

        factor = weather_speed_factor(wave_m, wind_kn)
        effective_speed_kn = BASE_SPEED_KN * factor
        sailing_hours = distance_nm / effective_speed_kn

        congestion_wait = CONGESTION_HOURS.get(b["name"], 0.0)
        leg_time_hours = sailing_hours + congestion_wait

        leg_departure = current_time
        arrival_before_wait = leg_departure + timedelta(hours=sailing_hours)
        arrival_after_wait = arrival_before_wait + timedelta(hours=congestion_wait)

        legs.append({
            "from": a["name"],
            "to": b["name"],
            "midpoint": {"lat": round(mid_lat, 4), "lon": round(mid_lon, 4)},
            "raw_distance_nm": round(raw_nm, 1),
            "correction_factor": correction,
            "distance_nm": round(distance_nm, 1),
            "wave_height_m": round(wave_m, 2),
            "wave_fallback_used": wave_fallback,
            "wind_speed_kn": round(wind_kn, 1),
            "wind_fallback_used": wind_fallback,
            "weather_factor": factor,
            "effective_speed_kn": round(effective_speed_kn, 2),
            "sailing_hours": round(sailing_hours, 2),
            "congestion_wait_hours": congestion_wait,
            "leg_time_hours": round(leg_time_hours, 2),
            "leg_departure_utc": leg_departure.isoformat(),
            "arrival_before_wait_utc": arrival_before_wait.isoformat(),
            "node_arrival_utc": arrival_after_wait.isoformat(),
        })

        total_distance_nm += distance_nm
        current_time = arrival_after_wait

    return legs, total_distance_nm, current_time


# ---------------------------------------------------------------------------
# 4. Console report + JSON output
# ---------------------------------------------------------------------------
def print_report(route, legs, total_distance_nm, departure_time_utc, final_eta_utc):
    print("=" * 78)
    print("CONTAINER SHIP ETA PREDICTION — Rotterdam -> Nhava Sheva/JNPT")
    print("=" * 78)
    print(f"Departure (UTC): {departure_time_utc.isoformat()}")
    print(f"Base speed:      {BASE_SPEED_KN:.1f} kn")
    print()

    for leg in legs:
        fallback_note = ""
        if leg["wave_fallback_used"] or leg["wind_fallback_used"]:
            fallback_note = "  [offline fallback weather used]"
        print(f"-- Leg: {leg['from']} -> {leg['to']}{fallback_note}")
        print(f"   Distance:          {leg['distance_nm']:.1f} nm "
              f"(raw {leg['raw_distance_nm']:.1f} nm x {leg['correction_factor']} routing factor)")
        print(f"   Weather:           wave {leg['wave_height_m']:.2f} m, wind {leg['wind_speed_kn']:.1f} kn "
              f"-> speed factor {leg['weather_factor']}")
        print(f"   Effective speed:   {leg['effective_speed_kn']:.2f} kn")
        print(f"   Sailing time:      {leg['sailing_hours']:.2f} h")
        print(f"   Congestion wait:   {leg['congestion_wait_hours']:.1f} h (at {leg['to']})")
        print(f"   Arrival at {leg['to']}: {leg['node_arrival_utc']}")
        print()

    total_hours = (final_eta_utc - departure_time_utc).total_seconds() / 3600.0
    print("=" * 78)
    print(f"Total distance:      {total_distance_nm:.1f} nm")
    print(f"Total voyage time:   {total_hours:.1f} h ({total_hours / 24.0:.2f} days)")
    print(f"PREDICTED ETA (UTC): {final_eta_utc.isoformat()}")
    print("=" * 78)


def write_json(path, route, legs, total_distance_nm, departure_time_utc, final_eta_utc):
    total_hours = (final_eta_utc - departure_time_utc).total_seconds() / 3600.0
    data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "departure_time_utc": departure_time_utc.isoformat(),
        "base_speed_kn": BASE_SPEED_KN,
        "route": route,
        "legs": legs,
        "totals": {
            "total_distance_nm": round(total_distance_nm, 1),
            "total_voyage_hours": round(total_hours, 2),
            "total_voyage_days": round(total_hours / 24.0, 2),
            "final_eta_utc": final_eta_utc.isoformat(),
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


def generate_dashboard(data, out_path, template_path):
    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()
    html = template.replace("__ETA_DATA_JSON__", json.dumps(data))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    departure_time_utc = datetime.now(timezone.utc)
    legs, total_distance_nm, final_eta_utc = build_voyage(ROUTE, departure_time_utc)
    print_report(ROUTE, legs, total_distance_nm, departure_time_utc, final_eta_utc)
    data = write_json("eta_result.json", ROUTE, legs, total_distance_nm, departure_time_utc, final_eta_utc)
    print("\nWrote eta_result.json")

    import os
    template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html")
    if os.path.exists(template_path):
        generate_dashboard(data, "dashboard.html", template_path)
        print("Wrote dashboard.html")


if __name__ == "__main__":
    main()
