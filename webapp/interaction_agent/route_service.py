"""Ad-hoc route, ETA, forecast and incident lookups for the interaction agent.

This is the bridge that lets the traveller ask about a journey that was never selected on the
dashboard. It does not re-implement anything: it reuses

  * ``webapp.routing``                for candidate paths, colouring and scoring,
  * ``webapp.live_readings``          for the latest TomTom free-flow speed per junction,
  * ``webapp.osm_graph``              for the cached road network,
  * :class:`LiveDataSources`           for Kafka-backed traffic, or its explicitly configured
                                      snapshot/HTTP fallback,
  * ``data/live/features.json``       (feature aggregator) and ``data/live/incidents.json``
                                      (incident monitoring agent) in snapshot mode,
  * ``JourneyAgent.register``         for confirmation-gated journey monitoring.

Every provider is injectable and resolved lazily, so constructing a service (and building the tool
registry) touches no file, no graph and no network until a tool is actually called.

The service never invents a number. When the model service is unreachable it still returns the
route's distance and a *free-flow* travel time (real TomTom free-flow speeds) and labels that basis
explicitly; it never presents a free-flow figure as traffic-aware, and never presents a prediction
as an observation.
"""
from __future__ import annotations

import math
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from webapp import routing
from webapp.interaction_agent import geo
from webapp.interaction_agent.severity import normalize_incident_severity

EARTH_RADIUS_M = 6371000.0
DEFAULT_K_PATHS = 3
CORRIDOR_LIMIT = 8
INCIDENT_STATES = ("active", "recovering", "watch")

# A monitoring request issues a short code the traveller must echo back. Only a code the *user* has
# echoed becomes valid, so the model can never authorise monitoring on its own.
CONFIRMATION_PREFIX = "CFM-"
CONFIRMATION_CODE_RE = re.compile(r"\bCFM-[0-9A-F]{6}\b")
CONFIRMATION_TTL_SECONDS = 900.0


def _out(availability, headline, details=None, data=None, ok=True, error=None):
    return {"ok": ok, "availability": availability, "headline": headline,
            "details": list(details or []), "data": data or {}, "error": error}


def _num(value, digits=1):
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


class ConfirmationLedger:
    """Server-side, user-validated confirmations for journey monitoring.

    A monitoring request issues a short one-time code, which the traveller is asked to echo back.
    The code only becomes usable once the traveller has echoed it in their *own* message -- the
    chat handler records that here, and the model never can. The model can see the code (it is in
    the tool result), but seeing it is not confirming it: the code stays unusable until a user
    message carries it. This is what stops the LLM from independently authorising monitoring.

    An injected ``now`` lets tests control expiry without sleeping.
    """

    def __init__(self, ttl_seconds=CONFIRMATION_TTL_SECONDS, now=None):
        self._ttl = ttl_seconds
        self._now = now or time.monotonic
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict[str, Any]] = {}   # code -> {fingerprint, confirmed, created}

    def _purge(self):
        cutoff = self._now() - self._ttl
        with self._lock:
            for code in [c for c, e in self._entries.items() if e["created"] < cutoff]:
                self._entries.pop(code, None)

    def issue(self, fingerprint):
        """Create a fresh, unconfirmed code for a route fingerprint. Returns the code."""
        self._purge()
        with self._lock:
            for _ in range(32):
                code = CONFIRMATION_PREFIX + secrets.token_hex(3).upper()
                if code not in self._entries:
                    self._entries[code] = {"fingerprint": str(fingerprint), "confirmed": False,
                                           "created": self._now()}
                    return code
            return None

    def confirm_from_message(self, message):
        """Mark any code the *user* echoed as confirmed. Returns the codes confirmed this call.

        This is the only path that can confirm a code: it is driven by the inbound user message at
        the API boundary, never by model output or a tool argument.
        """
        self._purge()
        confirmed = []
        with self._lock:
            for code in CONFIRMATION_CODE_RE.findall(str(message or "").upper()):
                entry = self._entries.get(code)
                if entry is not None and not entry["confirmed"]:
                    entry["confirmed"] = True
                    confirmed.append(code)
        return confirmed

    def is_confirmed(self, code, fingerprint):
        """True only when this exact code was echoed by the user AND matches the route."""
        self._purge()
        entry = self._entries.get(str(code or "").strip().upper())
        return bool(entry and entry["confirmed"] and entry["fingerprint"] == str(fingerprint))

    def consume(self, code):
        """Drop a code once it has been used, so it cannot authorise a second journey."""
        with self._lock:
            self._entries.pop(str(code or "").strip().upper(), None)


def _haversine_m(lat, lon, lats, lons):
    import numpy as np
    lat, lon = math.radians(lat), math.radians(lon)
    lats = np.radians(np.asarray(lats, dtype=float))
    lons = np.radians(np.asarray(lons, dtype=float))
    a = (np.sin((lats - lat) / 2) ** 2
         + math.cos(lat) * np.cos(lats) * np.sin((lons - lon) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


class _SpotIndex:
    """Nearest-junction lookup over the spots table, built once per DataFrame."""

    def __init__(self, spots):
        self.spots = spots
        self.lats = [float(value) for value in spots["lat"].tolist()]
        self.lons = [float(value) for value in spots["lon"].tolist()]
        self.names = [str(value) for value in spots["name"].tolist()]
        areas = spots["area"].tolist() if "area" in spots else [""] * len(self.lats)
        self.areas = [str(value) for value in areas]

    def nearest(self, lat, lon):
        distances = _haversine_m(lat, lon, self.lats, self.lons)
        index = int(distances.argmin())
        return {"index": index, "junction_id": "J%03d" % (index + 1),
                "name": self.names[index], "area": self.areas[index],
                "distance_m": float(distances[index]),
                "lat": self.lats[index], "lon": self.lons[index]}


class RouteService:
    """Plan routes, estimate ETAs, read forecasts and correlate incidents -- on demand."""

    def __init__(self, sources=None, graph_provider=None, spots_provider=None,
                 forecast_fetcher=None, incidents_provider=None, features_provider=None,
                 health_provider=None, free_flow_provider=None, journey_agent=None,
                 landmarks=None, confirmations=None):
        self.sources = sources
        self._graph_provider = graph_provider
        self._spots_provider = spots_provider
        self._forecast_fetcher = forecast_fetcher
        self._incidents_provider = incidents_provider
        self._features_provider = features_provider
        self._health_provider = health_provider
        self._free_flow_provider = free_flow_provider
        self.journey_agent = journey_agent
        self._landmarks = landmarks
        # The confirmation ledger is shared with the API so a user message can confirm a code the
        # monitoring tool issued. A private ledger is created only when none is supplied.
        self.confirmations = confirmations if confirmations is not None else ConfirmationLedger()
        self._entries = None
        self._spot_index = None
        self._last_free_flow_source = "snapshot"

    @classmethod
    def from_sources(cls, sources, journey_agent=None, confirmations=None):
        """Build a service on top of an existing :class:`LiveDataSources`-like reader."""
        return cls(sources=sources, journey_agent=journey_agent, confirmations=confirmations)

    # --------------------------------------------------------------- lazy providers
    def graph(self):
        if self._graph_provider is not None:
            return self._graph_provider()
        if self.sources is not None and callable(getattr(self.sources, "graph", None)):
            return self.sources.graph()
        from webapp.osm_graph import get_graph
        return get_graph()

    def spots(self):
        if self._spots_provider is not None:
            return self._spots_provider()
        if self.sources is not None and callable(getattr(self.sources, "spots", None)):
            return self.sources.spots()
        import pandas as pd
        from webapp.osm_graph import SPOTS_PATH
        return pd.read_csv(SPOTS_PATH)

    def forecast(self, horizon_min=None):
        fetcher = self._forecast_fetcher
        if fetcher is None and self.sources is not None:
            fetcher = getattr(self.sources, "forecast", None)
        if not callable(fetcher):
            return None
        try:
            payload = fetcher(horizon_min) if horizon_min is not None else fetcher()
        except TypeError:
            try:
                payload = fetcher()
            except Exception:
                return None
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if self._is_stale_payload(payload):
            payload = dict(payload)
            payload["_stale"] = True
        return payload

    def _is_stale_payload(self, payload):
        if not isinstance(payload, dict):
            return False
        if payload.get("_stale"):
            return True
        stamp = payload.get("made_at") or payload.get("timestamp")
        if not stamp:
            return (getattr(self.sources, "data_source_mode", "snapshot")
                    in ("kafka_only", "kafka_preferred"))
        try:
            text = str(stamp)
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            moment = datetime.fromisoformat(text)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            age = max(0.0, (datetime.now(timezone.utc) -
                           moment.astimezone(timezone.utc)).total_seconds() / 60.0)
        except (TypeError, ValueError):
            return True
        return age > float(getattr(self.sources, "stale_after_min", 10.0))

    def incidents(self):
        provider = self._incidents_provider
        if provider is None and self.sources is not None:
            provider = getattr(self.sources, "incidents", None)
        if not callable(provider):
            return None
        try:
            return provider()
        except Exception:
            return None

    def features(self):
        provider = self._features_provider
        if provider is None and self.sources is not None:
            provider = getattr(self.sources, "features", None)
        if not callable(provider):
            return None
        try:
            return provider()
        except Exception:
            return None

    def health(self):
        provider = self._health_provider
        if provider is None and self.sources is not None:
            provider = getattr(self.sources, "system_health", None)
        if not callable(provider):
            return None
        try:
            return provider()
        except Exception:
            return None

    def _available_horizons(self):
        reader = getattr(self.sources, "horizons", None)
        if callable(reader):
            try:
                return list(reader() or [])
            except Exception:
                return []
        if getattr(self.sources, "data_source_mode", "snapshot") != "snapshot":
            return []
        health = self.health()
        return [int(value) for value in (health or {}).get("horizons_min", [])
                if str(value).isdigit()]

    def free_flow(self):
        source_mode = getattr(self.sources, "data_source_mode", "snapshot")
        if source_mode != "snapshot":
            provider = getattr(self.sources, "kafka_free_flow_by_junction", None)
            payload = provider() if callable(provider) else None
            if payload is not None:
                self._last_free_flow_source = "kafka"
                if isinstance(payload, tuple) and len(payload) == 2:
                    if self._is_stale_payload({"timestamp": payload[1],
                                               "_data_source": "kafka"}):
                        self._last_free_flow_source = "kafka_stale"
                        return {}, payload[1]
                    return (payload[0] or {}), payload[1]
                return (payload or {}), None
            if source_mode == "kafka_only" or not getattr(
                    self.sources, "kafka_snapshot_fallback", False):
                self._last_free_flow_source = "kafka_unavailable"
                return {}, None
            self._last_free_flow_source = "snapshot_fallback"
        else:
            self._last_free_flow_source = "snapshot"
        provider = self._free_flow_provider
        if provider is None:
            from webapp import live_readings
            provider = live_readings.latest_free_flow_by_junction
        try:
            payload = provider()
        except Exception:
            return {}, None
        if isinstance(payload, tuple) and len(payload) == 2:
            return (payload[0] or {}), payload[1]
        return (payload or {}), None

    # --------------------------------------------------------------- gazetteer
    def entries(self):
        if self._entries is None:
            try:
                spots = self.spots()
            except Exception:
                spots = None
            self._entries = geo.build_entries(spots, landmarks=self._landmarks)
        return self._entries

    def resolve(self, query, limit=5):
        return geo.resolve(query, self.entries(), limit=limit)

    def _spot_index_for(self):
        if self._spot_index is None:
            self._spot_index = _SpotIndex(self.spots())
        return self._spot_index

    def _pick_place(self, label, query):
        """Resolve one endpoint. Returns (chosen, error_result)."""
        matches = self.resolve(query)
        if not matches:
            return None, _out("missing",
                              "I couldn't find '%s' among the places I know in Bangalore. "
                              "Could you give a landmark, area or main junction?" % query,
                              data={"unresolved": label, "query": query, "candidates": []})
        top = matches[0]
        strong = top["score"] >= 0.95
        ambiguous = (not strong and len(matches) > 1
                     and (top["score"] - matches[1]["score"]) < 0.10)
        if ambiguous:
            options = ", ".join(item["name"] for item in matches[:3])
            return None, _out("empty",
                              "I'm not sure which '%s' you mean. Did you mean %s?"
                              % (query, options),
                              data={"unresolved": label, "query": query, "candidates": matches})
        return top, None

    # --------------------------------------------------------------- routing
    def compute_routes(self, origin, destination, k_paths=DEFAULT_K_PATHS, horizon_min=None):
        """Resolve both endpoints and return ranked routes with their ETA basis.

        Returns ``{"ok": True, "origin": .., "destination": .., "routes": [...], "meta": {...}}``
        or ``{"ok": False, "result": <tool-shaped error>}``.
        """
        origin_place, error = self._pick_place("origin", origin)
        if error:
            return {"ok": False, "result": error}
        destination_place, error = self._pick_place("destination", destination)
        if error:
            return {"ok": False, "result": error}
        try:
            graph = self.graph()
        except FileNotFoundError:
            return {"ok": False, "result": _out(
                "unavailable",
                "The road network has not been built yet, so I can't plan a route. An operator can "
                "build it once with: python -m webapp.osm_graph")}
        except Exception:
            return {"ok": False, "result": _out(
                "unavailable", "The road network is unavailable right now, so I can't plan a route.")}
        try:
            candidates = routing.find_candidate_paths(
                graph, (origin_place["lat"], origin_place["lon"]),
                (destination_place["lat"], destination_place["lon"]),
                max(1, min(int(k_paths or DEFAULT_K_PATHS), DEFAULT_K_PATHS)))
        except routing.RoutingError as exc:
            return {"ok": False, "result": _out(
                "unavailable", "I couldn't find a drivable route between %s and %s: %s"
                % (origin_place["name"], destination_place["name"], exc))}
        except Exception:
            return {"ok": False, "result": _out(
                "unavailable", "Route planning failed unexpectedly for %s to %s."
                % (origin_place["name"], destination_place["name"]))}

        forecast = self.forecast(horizon_min)
        free_flow, free_flow_as_of = self.free_flow()
        nodes = None
        if (isinstance(forecast, dict) and not self._is_stale_payload(forecast)
                and isinstance(forecast.get("nodes"), list) and forecast["nodes"]):
            nodes = forecast["nodes"]
        routes = []
        for edges in candidates:
            routes.append(self._score_route(edges, nodes, free_flow))
        routes.sort(key=lambda item: item["summary"]["eta_min"])
        for rank, route in enumerate(routes, start=1):
            route["rank"] = rank
        incident_snapshot = self.incidents()
        self._add_incidents(routes, incident_snapshot)
        self._add_comparison(routes)
        basis = "traffic_aware" if nodes is not None else "free_flow"
        meta = {
            "basis": basis,
            "free_flow_as_of": free_flow_as_of,
            "data_provenance": {
                "forecast": (forecast or {}).get("_data_source") if isinstance(forecast, dict)
                else None,
                "incidents": (incident_snapshot.get("_data_source")
                              if isinstance(incident_snapshot, dict) else None),
                "free_flow": self._last_free_flow_source,
            },
            "forecast": None if not isinstance(forecast, dict) else {
                "available": not self._is_stale_payload(forecast),
                "stale": self._is_stale_payload(forecast),
                "horizon_min": forecast.get("horizon_min"),
                "mode": forecast.get("mode"), "forecast_for": forecast.get("forecast_for"),
                "sensor_coverage_pct": forecast.get("sensor_coverage_pct"),
                "warmup_steps": forecast.get("warmup_steps"),
                "data_age_min": forecast.get("data_age_min"),
                "warning": forecast.get("warning") or forecast.get("warmup_warning")},
            "forecast_unavailable_reason": (
                None if nodes is not None else
                "the latest forecast is stale" if self._is_stale_payload(forecast) else
                "the prediction service did not return a forecast"),
            "route_count": len(routes),
        }
        return {"ok": True, "origin": origin_place, "destination": destination_place,
                "routes": routes, "meta": meta}

    def _score_route(self, edges, nodes, free_flow):
        total_m = sum(float(edge.get("length_m") or 0.0) for edge in edges)
        if nodes is not None:
            segments = routing.colorize_path(edges, nodes, free_flow_by_junction=free_flow)
            score = routing.path_score(segments)
            junction_ids = list(dict.fromkeys(
                segment.get("junction_id") for segment in segments
                if segment.get("junction_id")))
            corridor = list(dict.fromkeys(
                segment.get("junction_name") for segment in segments
                if segment.get("junction_name")))
            summary = {
                "eta_min": _num(score.get("total_time_min")),
                "total_eta_min": _num(score.get("total_time_min")),
                "total_length_km": _num(score.get("total_length_km"), 2),
                "mean_speed_kmh": _num(score.get("mean_speed_kmh")),
                "pct_heavy": _num(score.get("pct_heavy")),
                "pct_moderate": _num(score.get("pct_moderate")),
                "pct_free": _num(score.get("pct_free")),
                "basis": "traffic_aware",
                "route_coverage_pct": None,
            }
            return {"summary": summary, "segments": segments, "junction_ids": junction_ids,
                    "corridor": corridor[:CORRIDOR_LIMIT], "spine": routing.route_spine(segments)}
        # No forecast: distance is exact (from the road graph) and the travel time is a free-flow
        # estimate from real TomTom free-flow speeds -- never a prediction.
        eta_min, coverage, junction_ids, corridor = self._free_flow_estimate(edges, free_flow)
        summary = {
            "eta_min": eta_min,
            "total_eta_min": eta_min,
            "total_length_km": _num(total_m / 1000.0, 2),
            "mean_speed_kmh": _num((total_m / 1000.0) / (eta_min / 60.0), 1) if eta_min else None,
            "pct_heavy": None, "pct_moderate": None, "pct_free": None,
            "basis": "free_flow",
            "route_coverage_pct": coverage,
        }
        return {"summary": summary, "segments": [], "junction_ids": junction_ids,
                "corridor": corridor[:CORRIDOR_LIMIT], "spine": []}

    def _free_flow_estimate(self, edges, free_flow):
        """Travel time from TomTom free-flow speeds. Distance is always exact; missing speeds fall
        back to the mean of the priced part, and coverage is reported so the caller can say so."""
        try:
            index = self._spot_index_for()
        except Exception:
            total_m = sum(float(edge.get("length_m") or 0.0) for edge in edges)
            return None, 0.0, [], []
        total_m, scored_m, seconds = 0.0, 0.0, 0.0
        junction_ids: List[str] = []
        corridor: List[str] = []
        for edge in edges:
            length = float(edge.get("length_m") or 0.0)
            total_m += length
            geometry = edge.get("geometry") or []
            midpoint = geometry[len(geometry) // 2] if geometry else None
            if midpoint is None:
                continue
            nearest = index.nearest(midpoint[0], midpoint[1])
            if nearest["junction_id"] not in junction_ids:
                junction_ids.append(nearest["junction_id"])
            if nearest["name"] not in corridor:
                corridor.append(nearest["name"])
            speed = free_flow.get(nearest["junction_id"])
            if speed and speed > 0:
                seconds += length / (speed * 1000.0 / 3600.0)
                scored_m += length
        if seconds and scored_m > 0:
            seconds += (total_m - scored_m) / (scored_m / seconds)
        eta_min = _num(seconds / 60.0) if seconds else None
        coverage = _num(100.0 * scored_m / max(total_m, 1.0))
        return eta_min, coverage, junction_ids, corridor

    def _add_incidents(self, routes, snapshot=None):
        if snapshot is None:
            snapshot = self.incidents()
        legacy_empty_is_known = (
            getattr(self.sources, "data_source_mode", "snapshot") == "snapshot"
            and snapshot is None)
        if legacy_empty_is_known:
            snapshot = {"active_events": []}
        available = (legacy_empty_is_known
                     or isinstance(snapshot, dict) and not self._is_stale_payload(snapshot))
        events = []
        if available:
            events = [event for event in (snapshot.get("active_events") or [])
                      if isinstance(event, dict)]
        for route in routes:
            route_junctions = {str(value) for value in route.get("junction_ids") or [] if value}
            matching = []
            for event in events:
                affected = {str(value) for value in (event.get("affected_junction_ids") or [])}
                if event.get("anchor_junction_id"):
                    affected.add(str(event["anchor_junction_id"]))
                if route_junctions & affected:
                    matching.append(event)
            route["incidents"] = [self._incident_view(event) for event in matching]
            route["incident_count"] = len(matching) if available else None
            route["incident_ids"] = [event.get("event_id") for event in matching]

    @staticmethod
    def _incident_view(event):
        return {
            "event_id": event.get("event_id"), "status": event.get("status"),
            "severity": event.get("severity"), "event_type": event.get("event_type"),
            "severity_class": normalize_incident_severity(event.get("severity")),
            "area": event.get("area"), "anchor_name": event.get("anchor_name"),
            "affected_junction_count": event.get("affected_junction_count"),
            "affected_junctions": [
                {"junction_id": item.get("junction_id"), "name": item.get("name"),
                 "area": item.get("area")}
                for item in (event.get("affected_junctions") or [])[:10]
                if isinstance(item, dict) and item.get("name")
            ],
            "avg_current_speed_kmh": event.get("avg_current_speed_kmh"),
            "avg_free_flow_speed_kmh": event.get("avg_free_flow_speed_kmh"),
            "avg_predicted_speed_kmh": event.get("avg_predicted_speed_kmh"),
            "forecast_horizon_min": event.get("forecast_horizon_min"),
            "model_mode": event.get("model_mode"), "updated_at": event.get("updated_at"),
        }

    @staticmethod
    def _add_comparison(routes):
        if not routes:
            return
        fastest = routes[0]["summary"]["eta_min"]
        for route in routes:
            eta = route["summary"]["eta_min"]
            if eta is None or fastest is None:
                route["gain_min"] = None
                route["gain_pct"] = None
                continue
            route["gain_min"] = _num(eta - fastest)
            route["gain_pct"] = _num(100.0 * (eta - fastest) / fastest) if fastest else None

    # --------------------------------------------------------------- formatting
    def plan(self, origin, destination, alternatives=True, horizon_min=None):
        """A route plan as a tool-shaped result. Never starts monitoring."""
        k_paths = DEFAULT_K_PATHS if alternatives else 1
        computed = self.compute_routes(origin, destination, k_paths=k_paths,
                                       horizon_min=horizon_min)
        if not computed["ok"]:
            return computed["result"]
        routes = computed["routes"]
        origin_place = computed["origin"]
        destination_place = computed["destination"]
        meta = computed["meta"]
        best = routes[0]
        basis_note = ("Traffic-aware (DCRNN forecast%s)" % (
            " at +%s min" % meta["forecast"]["horizon_min"]
            if meta["forecast"] and meta["forecast"].get("horizon_min") is not None else "")
            if meta["basis"] == "traffic_aware"
            else "Free-flow estimate (TomTom free-flow speeds; no live forecast available)")
        eta_text = ("%s min" % _num(best["summary"]["eta_min"])
                    if best["summary"]["eta_min"] is not None else "unknown")
        headline = ("%s to %s is about %s km and roughly %s by the fastest route (%s)."
                    % (origin_place["name"], destination_place["name"],
                       _num(best["summary"]["total_length_km"], 2), eta_text, basis_note))
        details = [self._route_line(route) for route in routes]
        incidents = best.get("incidents") or []
        if incidents:
            details.append("%d congestion event(s) on the fastest route: %s"
                           % (len(incidents),
                              "; ".join(self._incident_line(event) for event in incidents[:3])))
        elif best.get("incident_count") == 0:
            details.append("No active congestion events are recorded on the fastest route's "
                           "junctions right now (this does not guarantee the road is clear).")
        data = {
            "origin": origin_place, "destination": destination_place,
            "basis": meta["basis"], "forecast": meta["forecast"],
            "data_provenance": meta["data_provenance"],
            "forecast_unavailable_reason": meta["forecast_unavailable_reason"],
            "free_flow_as_of": meta["free_flow_as_of"],
            "route_count": meta["route_count"], "fastest_rank": best["rank"],
            "eta_min": best["summary"]["eta_min"],
            "total_eta_min": best["summary"]["total_eta_min"],
            "total_length_km": best["summary"]["total_length_km"],
            "routes": [self._route_data(route) for route in routes],
            "incident_count": best.get("incident_count"),
            "incidents": incidents,
            "route_incident_scope": "fastest_route",
            "monitoring_started": False,
        }
        availability = "live" if meta["basis"] == "traffic_aware" else "empty"
        return _out(availability, headline, details, data)

    @staticmethod
    def _route_line(route):
        summary = route["summary"]
        parts = ["Route %d: %s km, ETA %s min" % (
            route["rank"], _num(summary["total_length_km"], 2), _num(summary["eta_min"]))]
        if route.get("gain_min"):
            parts.append("%s min slower than the fastest" % _num(route["gain_min"]))
        if summary.get("pct_heavy") is not None:
            parts.append("%s%% heavy traffic" % _num(summary["pct_heavy"]))
        if route.get("incident_count"):
            parts.append("%d incident(s)" % route["incident_count"])
        corridor = route.get("corridor") or []
        if corridor:
            parts.append("via %s" % " - ".join(corridor[:6]))
        return ", ".join(parts)

    @staticmethod
    def _route_data(route):
        summary = dict(route["summary"])
        summary["rank"] = route["rank"]
        summary["gain_min"] = route.get("gain_min")
        summary["gain_pct"] = route.get("gain_pct")
        summary["corridor"] = route.get("corridor") or []
        summary["junction_ids"] = route.get("junction_ids") or []
        summary["incident_count"] = route.get("incident_count")
        summary["incident_ids"] = route.get("incident_ids") or []
        return summary

    @staticmethod
    def _incident_line(event):
        area = event.get("area") or event.get("anchor_name") or "unknown area"
        parts = ["%s: %s, %s" % (area, event.get("status") or "?",
                                 event.get("severity") or "?")]
        if event.get("avg_current_speed_kmh") is not None \
                and event.get("avg_free_flow_speed_kmh") is not None:
            parts.append("observed %s vs %s km/h free-flow"
                         % (_num(event.get("avg_current_speed_kmh")),
                            _num(event.get("avg_free_flow_speed_kmh"))))
        return ", ".join(parts)

    # --------------------------------------------------------------- location traffic
    def location_traffic(self, place):
        """Current observed + predicted traffic for one named place, from the feature snapshot and
        the latest forecast. Distinguishes observation from prediction."""
        matches = self.resolve(place)
        if not matches:
            return _out("missing",
                        "I couldn't find '%s' among the places I know in Bangalore." % place,
                        data={"query": place, "candidates": []})
        chosen = matches[0]
        features = self.features()
        area_row = None
        if isinstance(features, dict) and not self._is_stale_payload(features):
            needle = (chosen.get("area") or "").lower()
            name = (chosen.get("name") or "").lower()
            for area in features.get("areas") or []:
                if not isinstance(area, dict):
                    continue
                label = str(area.get("area") or "").lower()
                if (needle and needle == label) or (name and name == label):
                    area_row = area
                    break
        forecast = self.forecast(None)
        node = None
        if isinstance(forecast, dict) and not self._is_stale_payload(forecast):
            node = self._nearest_node(chosen["lat"], chosen["lon"], forecast.get("nodes") or [])
        incident_snapshot = self.incidents()
        incidents = self._incidents_near(chosen, incident_snapshot)
        feature_stale = isinstance(features, dict) and self._is_stale_payload(features)
        forecast_stale = isinstance(forecast, dict) and self._is_stale_payload(forecast)
        incident_stale = (isinstance(incident_snapshot, dict)
                          and self._is_stale_payload(incident_snapshot))
        data = {"place": chosen, "area_figures": None, "forecast": None,
                "data_provenance": {
                    "features": features.get("_data_source") if isinstance(features, dict) else None,
                    "forecast": forecast.get("_data_source") if isinstance(forecast, dict) else None,
                    "incidents": (incident_snapshot.get("_data_source")
                                  if isinstance(incident_snapshot, dict) else None),
                },
                "incident_count": None if incident_stale else len(incidents),
                "incidents": incidents}
        details = []
        if area_row is not None:
            observed = area_row.get("avg_current_speed_kmh")
            predicted = area_row.get("avg_predicted_speed_kmh")
            data["area_figures"] = {
                "area": area_row.get("area"),
                "overall_congestion_level": area_row.get("overall_congestion_level"),
                "avg_current_speed_kmh": observed,
                "avg_free_flow_speed_kmh": area_row.get("avg_free_flow_speed_kmh"),
                "avg_predicted_speed_kmh": predicted,
                "avg_delay_min_per_km": area_row.get("avg_delay_min_per_km"),
                "sensor_coverage_pct": area_row.get("sensor_coverage_pct"),
            }
            details.append("%s: %s; observed TomTom %s km/h, DCRNN forecast %s km/h"
                           % (area_row.get("area") or chosen["name"],
                              area_row.get("overall_congestion_level") or "unclassified",
                              _num(observed), _num(predicted)))
        if node is not None:
            data["forecast"] = {
                "junction_id": node.get("junction_id"), "name": node.get("name"),
                "current_kmh": node.get("current_kmh"), "predicted_kmh": node.get("predicted_kmh"),
                "band": node.get("band"), "horizon_min": forecast.get("horizon_min"),
                "mode": forecast.get("mode"),
            }
            details.append("Nearest monitored junction %s: observed %s km/h, forecast %s km/h (%s)"
                           % (node.get("name") or node.get("junction_id"),
                              _num(node.get("current_kmh")), _num(node.get("predicted_kmh")),
                              node.get("band") or "unclassified"))
        if incidents:
            details.append("Active events nearby: %s"
                           % "; ".join(self._incident_line(event) for event in incidents[:3]))
        if not details:
            return _out("stale" if (feature_stale or forecast_stale or incident_stale)
                        else "empty",
                        "I don't have a current traffic reading for %s right now."
                        % chosen["name"], data=data)
        availability = "live" if (area_row is not None or node is not None) else "empty"
        if feature_stale or forecast_stale or incident_stale:
            availability = "stale"
        headline = "Here is the current traffic around %s." % chosen["name"]
        return _out(availability, headline, details, data)

    def _nearest_node(self, lat, lon, nodes):
        usable = [node for node in nodes if isinstance(node, dict)
                  and node.get("lat") is not None and node.get("lon") is not None]
        if not usable:
            return None
        distances = _haversine_m(lat, lon, [node["lat"] for node in usable],
                                 [node["lon"] for node in usable])
        return usable[int(distances.argmin())]

    def _incidents_near(self, place, snapshot=None):
        if snapshot is None:
            snapshot = self.incidents()
        if not isinstance(snapshot, dict) or self._is_stale_payload(snapshot):
            return []
        needle_area = (place.get("area") or "").lower()
        needle_name = (place.get("name") or "").lower()
        matches = []
        for event in snapshot.get("active_events") or []:
            if not isinstance(event, dict):
                continue
            area = str(event.get("area") or "").lower()
            anchor = str(event.get("anchor_name") or "").lower()
            if (needle_area and (needle_area == area or needle_area in anchor)) \
                    or (needle_name and (needle_name in anchor or needle_name in area)):
                matches.append(self._incident_view(event))
        return matches

    # --------------------------------------------------------------- forecast
    def traffic_forecast(self, place=None, horizon_min=None):
        """DCRNN forecast for a place (or the whole city) at a supported horizon."""
        horizons = self._available_horizons()
        if horizon_min is not None:
            try:
                requested = int(horizon_min)
            except (TypeError, ValueError):
                return _out("unavailable", "I need the forecast horizon as a whole number of "
                                           "minutes.", data={"horizons_min": horizons})
            if horizons and requested not in horizons:
                return _out("unavailable",
                            "I can only forecast %s minutes ahead, not %d."
                            % (" or ".join(str(value) for value in horizons), requested),
                            data={"requested_horizon_min": requested, "horizons_min": horizons})
        forecast = self.forecast(horizon_min)
        if not isinstance(forecast, dict) or not forecast.get("nodes"):
            return _out("unavailable",
                        "The prediction service did not return a forecast, so I can't give a "
                        "traffic forecast right now.", data={"horizons_min": horizons})
        if self._is_stale_payload(forecast):
            return _out("stale", "The latest DCRNN forecast is stale; I can't present it as current.",
                        data={"horizons_min": horizons, "poll_id": forecast.get("poll_id"),
                              "forecast_for": forecast.get("forecast_for"),
                              "data_provenance": {"forecast": forecast.get("_data_source")}})
        nodes = forecast["nodes"]
        horizon = forecast.get("horizon_min")
        mode = forecast.get("mode")
        base = {"horizon_min": horizon, "mode": mode,
                "forecast_for": forecast.get("forecast_for"),
                "sensor_coverage_pct": forecast.get("sensor_coverage_pct"),
                "warmup_steps": forecast.get("warmup_steps"),
                "data_age_min": forecast.get("data_age_min"),
                "horizons_min": horizons,
                "poll_id": forecast.get("poll_id"),
                "data_source": forecast.get("_data_source"),
                "data_provenance": {"forecast": forecast.get("_data_source")}}
        if place:
            matches = self.resolve(place)
            if not matches:
                return _out("missing", "I couldn't find '%s' in Bangalore." % place,
                            data={**base, "query": place, "candidates": []})
            chosen = matches[0]
            node = self._nearest_node(chosen["lat"], chosen["lon"], nodes)
            data = {**base, "place": chosen,
                    "forecast": None if node is None else {
                        "junction_id": node.get("junction_id"), "name": node.get("name"),
                        "current_kmh": node.get("current_kmh"),
                        "predicted_kmh": node.get("predicted_kmh"),
                        "reference_kmh": node.get("reference_kmh"),
                        "band": node.get("band"), "area": node.get("area")}}
            headline = ("Forecast near %s at +%s min%s." % (
                chosen["name"], horizon,
                " (pipeline-test output, not an accuracy claim)" if mode == "pipeline_test" else ""))
            details = []
            if node is not None:
                details.append("%s: observed %s km/h, forecast %s km/h (%s)"
                               % (node.get("name") or node.get("junction_id"),
                                  _num(node.get("current_kmh")), _num(node.get("predicted_kmh")),
                                  node.get("band") or "unclassified"))
            return _out("live", headline, details, data)
        # City-wide forecast summary.
        predicted = [node.get("predicted_kmh") for node in nodes
                     if _num(node.get("predicted_kmh")) is not None]
        bands = {"free": 0, "moderate": 0, "heavy": 0}
        for node in nodes:
            if node.get("band") in bands:
                bands[node["band"]] += 1
        mean_predicted = _num(sum(predicted) / len(predicted), 1) if predicted else None
        headline = ("City-wide DCRNN forecast for +%s min: mean predicted speed %s km/h "
                    "(%d heavy, %d moderate, %d free junctions)."
                    % (horizon, mean_predicted, bands["heavy"], bands["moderate"], bands["free"]))
        if mode == "pipeline_test":
            headline += " This is pipeline-test output, not an accuracy claim."
        data = {**base, "node_count": len(nodes), "mean_predicted_kmh": mean_predicted,
                "band_counts": bands}
        return _out("live", headline, data=data)

    # --------------------------------------------------------------- areas to avoid
    def areas_to_avoid(self):
        """Areas and junctions that are currently congested, from the feature aggregator and the
        incident agent -- never from the model's own guesswork."""
        features = self.features()
        snapshot = self.incidents()
        features_source = features.get("_data_source") if isinstance(features, dict) else None
        incidents_source = snapshot.get("_data_source") if isinstance(snapshot, dict) else None
        features_stale = isinstance(features, dict) and self._is_stale_payload(features)
        incidents_stale = isinstance(snapshot, dict) and self._is_stale_payload(snapshot)
        if features_stale:
            features = None
        if incidents_stale:
            snapshot = None
        heavy_areas = []
        if isinstance(features, dict):
            for area in features.get("areas") or []:
                if isinstance(area, dict) and area.get("overall_congestion_level") == "heavy":
                    heavy_areas.append({
                        "area": area.get("area"),
                        "overall_congestion_level": area.get("overall_congestion_level"),
                        "avg_current_speed_kmh": area.get("avg_current_speed_kmh"),
                        "avg_delay_min_per_km": area.get("avg_delay_min_per_km"),
                        "sensor_coverage_pct": area.get("sensor_coverage_pct")})
        heavy_areas.sort(key=lambda item: (item.get("avg_delay_min_per_km") or 0.0), reverse=True)
        incidents = []
        incident_count = severe_incident_count = moderate_incident_count = None
        if isinstance(snapshot, dict):
            active_events = [event for event in snapshot.get("active_events") or []
                             if isinstance(event, dict)]
            incident_count = len(active_events)
            for event in active_events:
                if normalize_incident_severity(event.get("severity")) in ("high", "moderate"):
                    incidents.append(self._incident_view(event))
            severe_incident_count = sum(
                1 for item in incidents if item.get("severity_class") == "high")
            moderate_incident_count = sum(
                1 for item in incidents if item.get("severity_class") == "moderate")
        incidents.sort(key=lambda item: (
            0 if item.get("severity_class") == "high" else 1,
            str(item.get("area") or item.get("anchor_name") or "")))
        data = {"heavy_areas": heavy_areas, "area_count": len(heavy_areas),
                "incident_count": incident_count,
                "severe_incident_count": severe_incident_count,
                "moderate_incident_count": moderate_incident_count,
                "incidents": incidents,
                "features_age_min": None,
                "incidents_scope": "citywide",
                "data_provenance": {
                    "features": features_source,
                    "incidents": incidents_source,
                }}
        details = []
        for area in heavy_areas[:5]:
            details.append("%s: heavy, observed %s km/h, %s min/km delay"
                           % (area.get("area"), _num(area.get("avg_current_speed_kmh")),
                              _num(area.get("avg_delay_min_per_km"))))
        for event in incidents[:3]:
            details.append("Incident: %s" % self._incident_line(event))
        if not details:
            if features_stale or incidents_stale:
                return _out("stale",
                            "The latest area or incident data is stale, so I can't identify "
                            "current areas to avoid.", data=data)
            if not isinstance(features, dict) and not isinstance(snapshot, dict):
                return _out("missing",
                            "Neither the area-traffic snapshot nor the incident feed is available, "
                            "so I can't say which areas to avoid.", data=data)
            if not isinstance(features, dict) or not isinstance(snapshot, dict):
                return _out("unavailable",
                            "Some area or incident data is unavailable, so I can't make a complete "
                            "avoidance summary.", data=data)
            return _out("empty",
                        "No area is reporting heavy congestion and no high- or moderate-severity "
                        "incident is currently reported.", data=data)
        headline = ("%d area(s) are currently heavy; %d high-severity and %d moderate-severity "
                    "incident(s) are reported." % (
                        len(heavy_areas), severe_incident_count, moderate_incident_count))
        availability = ("stale" if features_stale or incidents_stale else
                        "live" if (heavy_areas or incidents) else "empty")
        return _out(availability, headline, details, data)

    # --------------------------------------------------------------- departure advice
    def suggest_departure(self, origin, destination):
        """Advice grounded strictly in the horizons the pipeline actually provides."""
        computed = self.compute_routes(origin, destination, k_paths=1, horizon_min=None)
        if not computed["ok"]:
            return computed["result"]
        best = computed["routes"][0]
        meta = computed["meta"]
        horizons = self._available_horizons()
        max_horizon = max(horizons) if horizons else None
        eta_min = best["summary"]["eta_min"]
        horizon_text = ("up to +%d minutes" % max_horizon if max_horizon is not None
                        else "only the next few minutes")
        data = {
            "origin": computed["origin"], "destination": computed["destination"],
            "route_count": meta["route_count"], "basis": meta["basis"],
            "eta_min": eta_min, "total_length_km": best["summary"]["total_length_km"],
            "gain_min": best.get("gain_min"), "horizons_min": horizons,
            "max_horizon_min": max_horizon, "forecast": meta["forecast"],
            "data_provenance": meta["data_provenance"],
            "departure_advice_scope": "current_conditions_only",
        }
        details = []
        if best.get("gain_min"):
            details.append("The fastest route is %s min shorter than the next option."
                           % _num(best["gain_min"]))
        if eta_min is not None:
            headline = ("Leaving now, %s to %s is about %s min. The traffic forecast only covers %s, "
                        "so I can't forecast conditions at an arbitrary later departure time."
                        % (computed["origin"]["name"], computed["destination"]["name"],
                           _num(eta_min), horizon_text))
        else:
            headline = ("I can plan the route but I don't have a travel-time estimate to base a "
                        "departure suggestion on right now.")
        if best.get("incident_count"):
            details.append("%d congestion event(s) are recorded on the fastest route; delaying a "
                           "few minutes may help but I can't promise a specific better time."
                           % best["incident_count"])
        return _out("live" if eta_min is not None else "empty", headline, details, data)

    # --------------------------------------------------------------- monitoring
    def start_monitoring(self, origin, destination, horizon_min=None, confirmation_token=None,
                         label=None, rank=1):
        """Start watching a route, but ONLY after the traveller has confirmed it.

        The model cannot authorise this. The first request returns the plan and a one-time code;
        the traveller must echo that code in their own message, which the API records in the shared
        :class:`ConfirmationLedger`. Only a code the *user* echoed, for this exact route, starts
        monitoring. A route estimate never starts monitoring on its own, and the model's own words
        (or a ``confirmed`` flag) are ignored entirely.
        """
        if self.journey_agent is None or not callable(
                getattr(self.journey_agent, "register", None)):
            return _out("unavailable",
                        "Journey monitoring is not available in this deployment, so I can plan the "
                        "route but I can't start watching it.",
                        data={"monitoring_started": False})
        computed = self.compute_routes(origin, destination, k_paths=DEFAULT_K_PATHS,
                                       horizon_min=horizon_min)
        if not computed["ok"]:
            return computed["result"]
        routes = computed["routes"]
        chosen = next((route for route in routes if route["rank"] == int(rank or 1)), routes[0])
        if chosen["summary"]["basis"] != "traffic_aware":
            return _out("unavailable",
                        "I can't start monitoring %s to %s right now because the prediction service "
                        "did not return a forecast to watch against."
                        % (computed["origin"]["name"], computed["destination"]["name"]),
                        data={"monitoring_started": False})
        price = {
            "total_length_km": chosen["summary"]["total_length_km"],
            "total_time_min": chosen["summary"]["eta_min"],
            "mean_speed_kmh": chosen["summary"]["mean_speed_kmh"],
            "pct_heavy": chosen["summary"]["pct_heavy"],
            "pct_moderate": chosen["summary"]["pct_moderate"],
            "pct_free": chosen["summary"]["pct_free"],
        }
        origin_place = computed["origin"]
        destination_place = computed["destination"]
        fingerprint = "%s>%s#%d" % (origin_place["name"], destination_place["name"], chosen["rank"])
        if not self.confirmations.is_confirmed(confirmation_token, fingerprint):
            code = self.confirmations.issue(fingerprint)
            return _out("live",
                        "%s to %s is about %s km, roughly %s min by route %d. To start watching it, "
                        "reply with the code %s -- I can't begin monitoring until then."
                        % (origin_place["name"], destination_place["name"],
                           _num(chosen["summary"]["total_length_km"], 2),
                           _num(chosen["summary"]["eta_min"]), chosen["rank"], code),
                        data={"monitoring_started": False, "requires_confirmation": True,
                              "confirmation_code": code,
                              "origin": origin_place, "destination": destination_place,
                              "route": self._route_data(chosen)})
        try:
            journey = self.journey_agent.register(
                {"lat": origin_place["lat"], "lon": origin_place["lon"]},
                {"lat": destination_place["lat"], "lon": destination_place["lon"]},
                horizon_min=int(horizon_min) if horizon_min is not None else 15,
                segments=chosen["segments"], score=price, rank=chosen["rank"],
                label=label or ("%s to %s" % (origin_place["name"], destination_place["name"])))
        except Exception:
            return _out("unavailable",
                        "I couldn't start monitoring that journey just now. Please try again.",
                        data={"monitoring_started": False})
        # A code authorises exactly one journey: drop it so it cannot be replayed.
        self.confirmations.consume(confirmation_token)
        return _out("live",
                    "Monitoring started: %s to %s, journey %s. I'll watch the route and tell you "
                    "about delays or a faster alternative."
                    % (origin_place["name"], destination_place["name"],
                       journey.get("journey_id")),
                    data={"monitoring_started": True, "confirmed": True,
                          "journey_id": journey.get("journey_id"),
                          "label": journey.get("label"),
                          "baseline_eta_min": journey.get("baseline_eta_min"),
                          "total_length_km": journey.get("total_length_km"),
                          "origin": origin_place, "destination": destination_place})
