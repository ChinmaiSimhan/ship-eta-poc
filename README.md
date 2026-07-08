# Ship ETA Predictor — Rotterdam → JNPT (POC)

A proof-of-concept that predicts the ETA of a container ship sailing from
Europe to India. It models the voyage as a route graph, pulls live weather
per leg, applies a port-congestion table, and rolls it all up into a
predicted arrival time — with a console report, a machine-readable JSON
file, and a Leaflet dashboard.

This is a POC for internal review, not a production system. See
[Production notes](#production-notes) for what would change before shipping.

## What it does

1. **Route** — Rotterdam (NL) → Strait of Gibraltar → Port Said → Suez →
   Jeddah (SA) → Nhava Sheva/JNPT (IN), modeled as a list of lat/lon nodes.
2. **Distance** — haversine (great-circle) distance between consecutive
   nodes, in nautical miles, multiplied by a per-leg correction factor to
   approximate real shipping-lane routing (a straight line is too short —
   e.g. the Suez Canal leg isn't a straight canal).
3. **Weather** — live wave height (Open-Meteo Marine API) and wind speed
   (Open-Meteo Forecast API) sampled at each leg's midpoint, converted into
   a speed penalty (0.60x–1.00x depending on sea state, extra penalty for
   wind > 25kn). Falls back to typical values if a call fails or returns no
   data (e.g. no marine data exists inside the Suez Canal).
4. **Congestion** — a static per-port wait-time table (Suez convoy queue,
   canal transit, JNPT anchorage, Rotterdam departure prep).
5. **ETA** — `effective_speed = 16kn × weather_factor`,
   `leg_time = distance / effective_speed + congestion_wait`, summed from
   departure (now, UTC) across all legs.

## Running it

Requires Python 3 and the `requests` package (everything else is stdlib).

```bash
pip install requests
python eta_predictor.py
```

This prints a per-leg console report and writes two files:

- **`eta_result.json`** — full machine-readable breakdown (route, per-leg
  distance/weather/speed/timing, totals)
- **`dashboard.html`** — a single-file Leaflet dashboard, generated from
  `dashboard_template.html` with the JSON data embedded inline (so it opens
  directly via `file://`, no server or build step needed)

## Files

| File | Purpose |
|---|---|
| `eta_predictor.py` | Route graph, distance/weather/congestion model, console report, JSON + dashboard generation |
| `dashboard_template.html` | Dashboard layout/styling with a `__ETA_DATA_JSON__` placeholder |
| `dashboard.html` | Generated output — open this in a browser |
| `eta_result.json` | Generated output — the same voyage data as JSON |

## Dashboard

Sidebar shows the predicted ETA, total distance/voyage time, and an
itinerary list of every stop (distance, wave height, wind, effective speed,
congestion wait, and whether that leg used live or fallback weather). The
map shows the route with numbered markers; clicking an itinerary row flies
the map to that stop and opens its detail popup.

## Configuring the route

Add, remove, or reorder stops by editing `ROUTE` in `eta_predictor.py`
(each entry is just `{"name", "country", "lat", "lon"}`). If a new leg isn't
listed in `LEG_CORRECTIONS`, it falls back to `DEFAULT_LEG_CORRECTION`. If a
new node isn't listed in `CONGESTION_HOURS`, it defaults to no wait.

## Production notes

Simplifications made for this POC, and what they'd be replaced by:

- **Vessel position** — static route nodes → live AIS position feed
  (MarineTraffic / VesselFinder API), with the route re-planned around the
  vessel's actual position and any live no-go zones.
- **Port congestion** — static hours table → MarineTraffic Port Congestion
  API or AIS anchorage-dwell-time analytics, refreshed live.
- **Speed model** — one constant base speed + weather factor applied
  uniformly → a vessel-specific speed-loss curve (or a small ML model
  trained on that vessel's noon-report history).
- **Weather sampling** — one midpoint per leg (simple lat/lon average, which
  can land on land for long legs) → several sample points along the actual
  great-circle track.

## Live run example

```
Total distance:      5,874.5 nm
Total voyage time:   423.9 h (17.66 days)
PREDICTED ETA (UTC): 2026-07-25T00:57:21Z
```
