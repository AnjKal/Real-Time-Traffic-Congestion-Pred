"""Offline tests for the Interaction Agent's Kafka-backed data source."""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from kafka_consumer import _deserialize_json
from kafka_topics import PREDICTIONS_TOPIC
from webapp.interaction_agent.config import ConfigError, InteractionConfig
from webapp.interaction_agent.kafka_data import KafkaInteractionData, TOPICS
from webapp.interaction_agent.route_service import RouteService
from webapp.interaction_agent.tools import (LiveDataSources, get_areas_to_avoid,
                                            get_congestion_summary, get_incidents)


JOURNEY_ID = "jr-ff466f71c8"


def stamp(minutes_ago=0):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()


def record(key, timestamp=None, offset=0):
    return type("Record", (), {
        "key": key.encode("utf-8") if isinstance(key, str) else key,
        "timestamp": timestamp,
        "offset": offset,
    })()


def forecast_message(poll_id="p1", timestamp=None, predicted=24.0):
    timestamp = timestamp or stamp()
    node = {"junction_id": "J001", "name": "Silk Board Junction", "area": "Silk Board",
            "lat": 12.9, "lon": 77.6, "current_kmh": 30.0, "predicted_kmh": predicted,
            "reference_kmh": 50.0, "speed_ratio": 0.48, "band": "heavy", "color": "#e74c3c"}
    return {
        "record_type": "forecast", "schema_version": 1, "poll_id": poll_id,
        "timestamp": timestamp, "made_at": timestamp, "successful_count": 1,
        "expected_count": 1, "sensor_coverage_pct": 100.0, "imputed_junctions": 0,
        "warmup_steps": 0, "input_batches": 12,
        "forecasts": {
            "15": {"horizon_min": 15, "input_last_slot": timestamp, "forecast_for": timestamp,
                   "nodes": [dict(node)], "made_at": timestamp, "step_minutes": 15,
                   "horizons_min": [15, 30], "mode": "live", "input_window_steps": 12,
                   "warmup_steps": 0, "input_batches": 12, "sensor_coverage_pct": 100.0,
                   "imputed_junctions": 0, "data_age_min": 0.0},
            "30": {"horizon_min": 30, "input_last_slot": timestamp, "forecast_for": timestamp,
                   "nodes": [dict(node, predicted_kmh=predicted + 2.0)], "made_at": timestamp,
                   "step_minutes": 15, "horizons_min": [15, 30], "mode": "live",
                   "input_window_steps": 12, "warmup_steps": 0, "input_batches": 12,
                   "sensor_coverage_pct": 100.0, "imputed_junctions": 0, "data_age_min": 0.0},
        },
    }


def feature_message(poll_id="p1", timestamp=None, level="heavy"):
    timestamp = timestamp or stamp()
    return {
        "record_type": "area_features", "schema_version": 1, "poll_id": poll_id,
        "timestamp": timestamp, "made_at": timestamp, "step_minutes": 15,
        "data_age_min": 0.0, "sensor_coverage_pct": 100.0, "area_count": 1,
        "areas": [{
            "area": "Silk Board", "total_junction_count": 1, "reporting_junction_count": 1,
            "sensor_coverage_pct": 100.0, "avg_current_speed_kmh": 12.0,
            "avg_free_flow_speed_kmh": 50.0, "avg_predicted_speed_kmh": 15.0,
            "congestion_distribution": {"free": 0, "moderate": 0, "heavy": 1},
            "overall_congestion_level": level, "avg_delay_min_per_km": 0.5,
        }],
    }


def incident_message(status="active", updated_at=None, event_id="ce-j001-event",
                     source_poll_id="p1"):
    return {
        "record_type": "congestion_event", "schema_version": 1,
        "event_id": event_id, "event_type": "observed_slowdown", "status": status,
        "severity": "high", "area": "Silk Board", "anchor_junction_id": "J001",
        "anchor_name": "Silk Board Junction", "affected_junction_ids": ["J001"],
        "affected_junction_count": 1, "avg_current_speed_kmh": 12.0,
        "avg_free_flow_speed_kmh": 50.0, "avg_predicted_speed_kmh": 15.0,
        "first_seen": stamp(2), "last_seen": updated_at or stamp(),
        "updated_at": updated_at or stamp(), "source_poll_id": source_poll_id,
        "model_mode": "live", "sensor_coverage_pct": 100.0,
    }


def journey_message(action="watch", status="active", updated_at=None, tick=1):
    return {
        "record_type": "journey_event", "schema_version": 1, "journey_id": JOURNEY_ID,
        "poll_id": "p1", "tick": tick, "action": action, "status": status,
        "label": "Home to Office", "eta_min": 27.0, "baseline_eta_min": 26.0,
        "eta_delta_min": 1.0, "remaining_eta_min": 18.0, "remaining_km": 8.1,
        "progress_pct": 40.0, "progress_source": "simulator", "elapsed_min": 9.0,
        "incidents_ahead": 0, "incident_ids": [], "confidence": "medium",
        "rationale": "The current route remains suitable.", "evidence": ["route_assessed"],
        "alternative": None, "tool_calls": [], "sensor_coverage_pct": 100.0,
        "switch_count": 0, "updated_at": updated_at or stamp(),
    }


class FakeConsumer:
    def __init__(self, bootstrap_servers, topic, group_id, on_message, **kwargs):
        self.topic = topic
        self.group_id = group_id
        self.on_message = on_message
        self.kwargs = kwargs
        self.started = False

    def start(self):
        self.started = True
        self.kwargs["on_state"]("connected", None)

    def close(self):
        self.kwargs["on_state"]("stopped", None)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


class KafkaCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = KafkaInteractionData("broker:29092", instance_id="test")

    def test_raw_topic_assembles_only_completed_polls_and_keeps_source_metadata(self):
        self.cache._on_raw_message({
            "record_type": "reading", "poll_id": "p1", "timestamp": stamp(),
            "junction_id": "J001", "currentSpeed": 22.0, "freeFlowSpeed": 45.0,
        })
        self.assertIsNone(self.cache.raw_poll())
        self.cache._on_raw_message({
            "record_type": "poll_complete", "poll_id": "p1", "timestamp": stamp(),
            "expected_count": 1, "successful_count": 1, "failed_count": 0,
        })
        poll = self.cache.raw_poll()
        self.assertEqual(poll["poll_id"], "p1")
        self.assertEqual(poll["readings"][0]["currentSpeed"], 22.0)
        self.assertEqual(self.cache.free_flow_by_junction()[0], {"J001": 45.0})

    def test_raw_duplicate_and_older_completed_polls_do_not_replace_latest(self):
        latest = stamp()
        older = stamp(1)
        self.cache._on_raw_message({"record_type": "reading", "poll_id": "new",
                                    "timestamp": latest, "junction_id": "J001",
                                    "currentSpeed": 20})
        marker = {"record_type": "poll_complete", "poll_id": "new", "timestamp": latest}
        self.cache._on_raw_message(marker)
        self.cache._on_raw_message({"record_type": "reading", "poll_id": "old",
                                    "timestamp": older, "junction_id": "J001",
                                    "currentSpeed": 10})
        self.cache._on_raw_message(dict(marker, poll_id="old", timestamp=older))
        self.cache._on_raw_message(marker)
        self.assertEqual(self.cache.raw_poll()["poll_id"], "new")

    def test_predictions_retain_all_horizons_and_ignore_duplicates_and_old_polls(self):
        latest = forecast_message("new")
        older = forecast_message("old", stamp(1), predicted=10.0)
        self.cache._on_prediction(latest)
        self.cache._on_prediction(latest)
        self.cache._on_prediction(older)
        self.assertEqual(self.cache.horizons(), [15, 30])
        self.assertEqual(self.cache.forecast(30)["nodes"][0]["predicted_kmh"], 26.0)
        self.assertEqual(self.cache.forecast(15)["poll_id"], "new")
        self.assertEqual(self.cache.forecast(15)["_data_source"], "kafka")

    def test_features_topic_stores_latest_complete_area_snapshot(self):
        self.cache._on_features(feature_message("p1"))
        self.cache._on_features(feature_message("p1"))
        self.cache._on_features(feature_message("p0", stamp(1), level="free"))
        self.assertEqual(self.cache.features()["poll_id"], "p1")
        self.assertEqual(self.cache.features()["areas"][0]["overall_congestion_level"], "heavy")

    def test_incident_updates_resolution_out_of_order_and_tombstones(self):
        now = stamp()
        self.cache._on_incident(incident_message("active", now), record("ce-j001-event", 10000, 1))
        self.cache._on_incident(incident_message("active", stamp(2), source_poll_id="older"),
                                record("ce-j001-event", 9000, 2))
        self.assertEqual(self.cache.incidents()["active_events"][0]["status"], "active")
        self.cache._on_incident(incident_message("resolved", stamp(), source_poll_id="p2"),
                                record("ce-j001-event", 11000, 3))
        snapshot = self.cache.incidents()
        self.assertEqual(snapshot["active_events"], [])
        self.assertEqual(snapshot["recent_resolved"][0]["status"], "resolved")
        self.cache._on_incident(None, record("ce-j001-event", 12000, 4))
        self.assertEqual(self.cache.incidents()["active_events"], [])
        self.assertEqual(self.cache.incidents()["recent_resolved"], [])

    def test_journey_completion_is_authoritative_and_tombstone_removes_it(self):
        self.cache._on_journey(journey_message(updated_at=stamp(), tick=2),
                               record(JOURNEY_ID, 20000, 2))
        self.cache._on_journey(journey_message(updated_at=stamp(2), tick=1),
                               record(JOURNEY_ID, 19000, 1))
        completed = journey_message(action="arrived", status="arrived", tick=3)
        self.cache._on_journey(completed, record(JOURNEY_ID, 21000, 3))
        decisions, tombstones, seen = self.cache.journey_decisions()
        self.assertTrue(seen)
        self.assertEqual(decisions[JOURNEY_ID]["status"], "arrived")
        self.cache._on_journey(None, record(JOURNEY_ID, 22000, 4))
        decisions, tombstones, _ = self.cache.journey_decisions()
        self.assertNotIn(JOURNEY_ID, decisions)
        self.assertIn(JOURNEY_ID, tombstones)

    def test_reconstruction_uses_fresh_agent_groups_and_earliest_for_all_topics(self):
        made = []
        def factory(*args, **kwargs):
            consumer = FakeConsumer(*args, **kwargs)
            made.append(consumer)
            return consumer
        cache = KafkaInteractionData("broker:29092", consumer_factory=factory,
                                     instance_id="boot-a")
        self.assertTrue(cache.start())
        self.assertEqual({consumer.topic for consumer in made}, set(TOPICS))
        self.assertTrue(all(c.kwargs["auto_offset_reset"] == "earliest" for c in made))
        self.assertEqual(len({c.group_id for c in made}), 5)
        self.assertTrue(all(c.group_id.startswith("interaction-agent-boot-a-") for c in made))
        self.assertEqual(cache.status()["subscribed_topics"], list(TOPICS))
        cache.stop()
        cache.stop()

    def test_start_is_thread_safe_and_idempotent(self):
        made = []
        def factory(*args, **kwargs):
            consumer = FakeConsumer(*args, **kwargs)
            made.append(consumer)
            return consumer
        cache = KafkaInteractionData("broker:29092", consumer_factory=factory)
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda unused: cache.start(), range(4)))
        self.assertEqual(sum(bool(result) for result in results), 1)
        self.assertEqual(len(made), 5)
        cache.stop()

    def test_kafka_startup_failure_is_visible_and_leaves_cache_unready(self):
        def unavailable(*args, **kwargs):
            raise RuntimeError("broker unavailable")
        cache = KafkaInteractionData("broker:29092", consumer_factory=unavailable)
        with self.assertLogs("webapp.interaction_agent.kafka_data", level="ERROR"):
            self.assertFalse(cache.start())
        status = cache.status()
        self.assertFalse(status["connected"])
        self.assertTrue(all(not ready for ready in status["cache_ready"].values()))
        self.assertTrue(all(item["connection_state"] == "error"
                            for item in status["topics"].values()))

    def test_tombstones_decode_as_none(self):
        self.assertIsNone(_deserialize_json(None))
        self.assertEqual(_deserialize_json(b'{"record_type":"forecast"}'),
                         {"record_type": "forecast"})

    def test_status_reports_cache_readiness_and_freshness(self):
        self.cache._on_prediction(forecast_message())
        status = self.cache.status()
        self.assertTrue(status["cache_ready"][PREDICTIONS_TOPIC])
        self.assertIsNotNone(status["topics"][PREDICTIONS_TOPIC]["last_producer_timestamp"])
        self.assertEqual(status["topics"][PREDICTIONS_TOPIC]["data_provenance"], "kafka")


class KafkaSourcesAndToolTests(unittest.TestCase):
    def test_kafka_only_never_falls_back_to_present_snapshot_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "incidents.json"), "w") as handle:
                json.dump({"made_at": stamp(), "active_events": []}, handle)
            sources = LiveDataSources(live_dir=tmp, data_source_mode="kafka_only",
                                      kafka_bootstrap_servers="broker:29092",
                                      kafka_data=KafkaInteractionData("broker:29092"),
                                      health_fetcher=lambda: None)
            self.assertIsNone(sources.incidents())
            self.assertEqual(get_incidents(sources)["availability"], "unavailable")

    def test_preferred_snapshot_fallback_is_explicit_and_preserves_staleness(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "incidents.json"), "w") as handle:
                json.dump({"made_at": stamp(30), "active_events": [incident_message()]}, handle)
            no_fallback = LiveDataSources(live_dir=tmp, data_source_mode="kafka_preferred",
                                          kafka_bootstrap_servers="broker:29092",
                                          kafka_data=KafkaInteractionData("broker:29092"))
            self.assertIsNone(no_fallback.incidents())
            fallback = LiveDataSources(
                live_dir=tmp, data_source_mode="kafka_preferred",
                kafka_snapshot_fallback=True, kafka_bootstrap_servers="broker:29092",
                kafka_data=KafkaInteractionData("broker:29092"), stale_after_min=10)
            self.assertEqual(fallback.incidents()["_data_source"], "snapshot_fallback")
            result = get_incidents(fallback)
            self.assertEqual(result["availability"], "stale")
            self.assertEqual(result["data"]["data_provenance"], "snapshot_fallback")

    def test_snapshot_mode_remains_offline_and_kafka_only_config_requires_bootstrap(self):
        config = InteractionConfig.from_env({})
        self.assertEqual(config.data_source_mode, "snapshot")
        with self.assertRaises(ConfigError):
            InteractionConfig.from_env({"INTERACTION_DATA_SOURCE_MODE": "kafka_only"})
        preferred = InteractionConfig.from_env({
            "INTERACTION_DATA_SOURCE_MODE": "kafka_preferred",
            "INTERACTION_KAFKA_SNAPSHOT_FALLBACK": "true",
            "KAFKA_BOOTSTRAP_SERVERS": "broker:29092",
        })
        self.assertTrue(preferred.kafka_snapshot_fallback)

    def test_kafka_backed_tools_return_current_payloads_and_provenance(self):
        cache = KafkaInteractionData("broker:29092")
        cache._on_prediction(forecast_message())
        cache._on_features(feature_message())
        cache._on_incident(incident_message(), record("ce-j001-event", 10000, 1))
        sources = LiveDataSources(
            data_source_mode="kafka_only", kafka_bootstrap_servers="broker:29092",
            kafka_data=cache, health_fetcher=lambda: {"ready": True, "horizons_min": [15, 30]})
        incidents = get_incidents(sources)
        summary = get_congestion_summary(sources)
        avoid = get_areas_to_avoid(RouteService.from_sources(sources))
        forecast = RouteService.from_sources(sources).traffic_forecast(horizon_min=15)
        self.assertEqual(incidents["availability"], "live")
        self.assertEqual(incidents["data"]["data_provenance"], "kafka")
        self.assertEqual(summary["data"]["data_provenance"], "kafka")
        self.assertEqual(avoid["availability"], "live")
        self.assertEqual(avoid["data"]["data_provenance"]["features"], "kafka")
        self.assertEqual(forecast["availability"], "live")
        self.assertEqual(forecast["data"]["data_provenance"]["forecast"], "kafka")

    def test_stale_kafka_forecast_is_not_returned_as_live(self):
        cache = KafkaInteractionData("broker:29092")
        cache._on_prediction(forecast_message(timestamp=stamp(60)))
        sources = LiveDataSources(data_source_mode="kafka_only",
                                  kafka_bootstrap_servers="broker:29092",
                                  kafka_data=cache, stale_after_min=10,
                                  health_fetcher=lambda: {"horizons_min": [15, 30]})
        result = RouteService.from_sources(sources).traffic_forecast(horizon_min=15)
        self.assertEqual(result["availability"], "stale")
        self.assertEqual(result["data"]["data_provenance"]["forecast"], "kafka")

    def test_journey_event_overrides_decision_without_inventing_route_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = os.path.join(tmp, "journey_state.json")
            with open(state_path, "w") as handle:
                json.dump({"journeys": {
                    JOURNEY_ID: {"journey_id": JOURNEY_ID, "status": "active",
                                 "origin": "Home", "destination": "Office",
                                 "updated_at": stamp(), "total_length_km": 9.0}},
                    "decisions": {JOURNEY_ID: [{"journey_id": JOURNEY_ID,
                                                "action": "old", "updated_at": stamp(3)}]}},
                          handle)
            cache = KafkaInteractionData("broker:29092")
            cache._on_journey(journey_message(action="watch", tick=2),
                              record(JOURNEY_ID, 20000, 2))
            sources = LiveDataSources(
                live_dir=tmp, data_source_mode="kafka_only",
                kafka_bootstrap_servers="broker:29092", kafka_data=cache)
            journey = sources.journey(JOURNEY_ID)
            self.assertEqual(journey["origin"], "Home")
            self.assertEqual(journey["destination"], "Office")
            self.assertEqual(journey["decision"]["action"], "watch")
            self.assertEqual(journey["_decision_source"], "kafka")
            cache._on_journey(None, record(JOURNEY_ID, 22000, 4))
            journey = sources.journey(JOURNEY_ID)
            self.assertIsNone(journey["decision"])
            self.assertEqual(journey["_decision_source"], "kafka_tombstone")


if __name__ == "__main__":
    unittest.main()
