"""Latest-state Kafka cache for the User Interaction Agent.

The cache retains only the newest complete poll/envelope or the newest keyed event. It never
passes a topic stream to the LLM; callers request one current snapshot at tool invocation time.
"""
from __future__ import annotations

import copy
import logging
import threading
import uuid
from collections import deque
from datetime import datetime, timezone

from kafka_consumer import JsonConsumer, RawPollAssembler
from kafka_topics import (CONGESTION_EVENTS_TOPIC, FEATURES_TOPIC, JOURNEY_EVENTS_TOPIC,
                          PREDICTIONS_TOPIC, RAW_TOPIC)

LOG = logging.getLogger(__name__)

TOPICS = (RAW_TOPIC, PREDICTIONS_TOPIC, FEATURES_TOPIC, CONGESTION_EVENTS_TOPIC,
          JOURNEY_EVENTS_TOPIC)
GROUP_PREFIX = "interaction-agent"
MAX_SEEN_POLLS = 2048
MAX_RECENT_RESOLVED = 100


def _iso_now():
    return datetime.now(timezone.utc).isoformat()


def _parse_timestamp(value):
    if not value:
        return None
    try:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        result = datetime.fromisoformat(text)
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _record_epoch(record):
    timestamp = getattr(record, "timestamp", None)
    if timestamp is None:
        return None
    try:
        return float(timestamp) / 1000.0
    except (TypeError, ValueError):
        return None


def _record_offset(record):
    try:
        return int(record.offset)
    except (AttributeError, TypeError, ValueError):
        return -1


def _record_key(record):
    key = getattr(record, "key", None)
    if isinstance(key, bytes):
        return key.decode("utf-8")
    return None if key is None else str(key)


class KafkaInteractionData:
    """Thread-safe in-memory projection of the five existing traffic topics."""

    def __init__(self, bootstrap_servers, consumer_factory=None, instance_id=None):
        self.bootstrap_servers = (bootstrap_servers or "").strip()
        self.consumer_factory = consumer_factory or JsonConsumer
        self.instance_id = instance_id or uuid.uuid4().hex[:12]
        self._lock = threading.RLock()
        self._consumers = []
        self._started = False
        self._stop_event = None
        self._raw_assembler = RawPollAssembler(self._accept_raw_poll)
        self._raw_poll = None
        self._prediction = None
        self._features = None
        self._incidents = {}
        self._incident_versions = {}
        self._incident_tombstones = {}
        self._incident_seen = False
        self._incident_watermark = None
        self._journey_decisions = {}
        self._journey_versions = {}
        self._journey_tombstones = {}
        self._journeys_seen = False
        self._seen_polls = {topic: set() for topic in
                            (RAW_TOPIC, PREDICTIONS_TOPIC, FEATURES_TOPIC)}
        self._poll_order = {topic: deque() for topic in
                            (RAW_TOPIC, PREDICTIONS_TOPIC, FEATURES_TOPIC)}
        self._topic_status = {
            topic: {"connected": False, "connection_state": "not_started",
                    "last_message_at": None, "last_producer_timestamp": None,
                    "last_record_timestamp": None, "last_offset": None, "last_error": None}
            for topic in TOPICS
        }

    def start(self):
        """Start independent consumers with fresh groups so every process rebuilds its cache."""
        with self._lock:
            if self._started:
                return False
            self._started = True
            if not self.bootstrap_servers:
                for status in self._topic_status.values():
                    status["connection_state"] = "not_configured"
                return False

            self._stop_event = threading.Event()
            definitions = [
                (RAW_TOPIC, self._on_raw_message, True, False),
                (PREDICTIONS_TOPIC, self._on_prediction, False, False),
                (FEATURES_TOPIC, self._on_features, False, False),
                (CONGESTION_EVENTS_TOPIC, self._on_incident, False, True),
                (JOURNEY_EVENTS_TOPIC, self._on_journey, False, True),
            ]
            for topic, handler, assemble_raw, include_record in definitions:
                group_id = "%s-%s-%s" % (GROUP_PREFIX, self.instance_id, topic.rsplit(".", 1)[-1])
                try:
                    consumer = self.consumer_factory(
                        self.bootstrap_servers, topic, group_id,
                        handler,
                        stop_event=self._stop_event,
                        auto_offset_reset="earliest",
                        commit_when=(lambda handled: bool(handled)) if assemble_raw else None,
                        include_record=include_record,
                        on_state=self._state_callback(topic))
                    self._consumers.append(consumer)
                    consumer.start()
                except Exception as exc:
                    self._set_connection(topic, "error", str(exc))
                    LOG.exception("Could not start Interaction Agent consumer for %s", topic)
            return bool(self._consumers)

    def stop(self, timeout=5.0):
        with self._lock:
            consumers = list(self._consumers)
            self._consumers = []
            self._started = False
            stop_event = self._stop_event
            self._stop_event = None
        if stop_event is not None:
            stop_event.set()
        for consumer in consumers:
            try:
                consumer.close()
            except Exception:
                LOG.exception("Could not close Interaction Agent Kafka consumer")
        for consumer in consumers:
            try:
                if consumer.is_alive() and consumer is not threading.current_thread():
                    consumer.join(timeout=timeout)
            except (AttributeError, RuntimeError):
                LOG.exception("Could not join Interaction Agent Kafka consumer")
        with self._lock:
            for topic in TOPICS:
                if self._topic_status[topic]["connection_state"] != "not_configured":
                    self._topic_status[topic]["connected"] = False
                    self._topic_status[topic]["connection_state"] = "stopped"

    def _state_callback(self, topic):
        return lambda state, error=None: self._set_connection(topic, state, error)

    def _set_connection(self, topic, state, error=None):
        with self._lock:
            status = self._topic_status[topic]
            status["connection_state"] = state
            status["connected"] = state == "connected"
            status["last_error"] = error

    def _mark_message(self, topic, message, record=None):
        timestamp = None
        if isinstance(message, dict):
            timestamp = (message.get("updated_at") or message.get("made_at")
                         or message.get("timestamp"))
        with self._lock:
            status = self._topic_status[topic]
            status["last_message_at"] = _iso_now()
            if timestamp:
                status["last_producer_timestamp"] = timestamp
            record_epoch = _record_epoch(record)
            if record_epoch is not None:
                status["last_record_timestamp"] = datetime.fromtimestamp(
                    record_epoch, tz=timezone.utc).isoformat()
            if record is not None and getattr(record, "offset", None) is not None:
                status["last_offset"] = _record_offset(record)
            status["last_error"] = None

    @staticmethod
    def _message_epoch(message, *fields):
        if not isinstance(message, dict):
            return None
        for field in fields:
            parsed = _parse_timestamp(message.get(field))
            if parsed is not None:
                return parsed.timestamp()
        return None

    def _remember_poll(self, topic, poll_id):
        if not poll_id:
            return False
        seen = self._seen_polls[topic]
        order = self._poll_order[topic]
        if poll_id in seen:
            return False
        seen.add(poll_id)
        order.append(poll_id)
        while len(order) > MAX_SEEN_POLLS:
            seen.discard(order.popleft())
        return True

    def _on_raw_message(self, message):
        self._mark_message(RAW_TOPIC, message)
        if not isinstance(message, dict):
            LOG.warning("Ignoring non-object record on %s", RAW_TOPIC)
            return True
        return self._raw_assembler.handle(message)

    def _accept_raw_poll(self, poll_id, timestamp, readings, marker):
        poll_id = str(poll_id or "")
        epoch = _parse_timestamp(timestamp)
        if not poll_id or epoch is None:
            LOG.warning("Ignoring completed raw poll without a valid id or timestamp")
            return
        with self._lock:
            if not self._remember_poll(RAW_TOPIC, poll_id):
                return
            previous = self._raw_poll
            if previous is not None:
                old_epoch = self._message_epoch(previous, "timestamp")
                if old_epoch is not None and epoch.timestamp() < old_epoch:
                    return
            self._raw_poll = {
                "record_type": "raw_poll",
                "poll_id": poll_id,
                "timestamp": timestamp,
                "expected_count": marker.get("expected_count"),
                "successful_count": marker.get("successful_count"),
                "failed_count": marker.get("failed_count"),
                "readings": copy.deepcopy(readings),
                "_data_source": "kafka",
            }

    def _accept_poll_message(self, topic, message, record, attribute, timestamp_fields):
        self._mark_message(topic, message, record)
        if not isinstance(message, dict) or not message.get("poll_id"):
            LOG.warning("Ignoring %s record without a poll_id", topic)
            return
        poll_id = str(message["poll_id"])
        epoch = self._message_epoch(message, *timestamp_fields)
        if epoch is None:
            LOG.warning("Ignoring %s poll %s without a valid timestamp", topic, poll_id)
            return
        with self._lock:
            if not self._remember_poll(topic, poll_id):
                return
            previous = getattr(self, attribute)
            if previous is not None:
                old_epoch = self._message_epoch(previous, *timestamp_fields)
                if old_epoch is not None and epoch < old_epoch:
                    return
            snapshot = copy.deepcopy(message)
            snapshot["_data_source"] = "kafka"
            setattr(self, attribute, snapshot)

    def _on_prediction(self, message):
        self._accept_poll_message(PREDICTIONS_TOPIC, message, None, "_prediction",
                                  ("timestamp", "made_at"))

    def _on_features(self, message):
        self._accept_poll_message(FEATURES_TOPIC, message, None, "_features",
                                  ("made_at", "timestamp"))

    def _on_raw_poll_marker(self, message):
        self._mark_message(RAW_TOPIC, message)

    def _on_incident(self, message, record):
        self._mark_message(CONGESTION_EVENTS_TOPIC, message, record)
        key = _record_key(record)
        with self._lock:
            self._incident_seen = True
            if message is None:
                if not key:
                    LOG.warning("Ignoring incident tombstone without a Kafka key")
                    return
                epoch = _record_epoch(record)
                offset = _record_offset(record)
                self._incidents.pop(key, None)
                self._incident_versions.pop(key, None)
                self._incident_tombstones[key] = (epoch, offset)
                if epoch is not None:
                    self._incident_watermark = max(epoch, self._incident_watermark or epoch)
                return
            if not isinstance(message, dict) or not message.get("event_id"):
                LOG.warning("Ignoring malformed incident event")
                return
            event_id = str(message["event_id"])
            epoch = self._message_epoch(message, "updated_at", "last_seen", "timestamp")
            if epoch is None:
                LOG.warning("Ignoring incident %s without a valid update timestamp", event_id)
                return
            offset = _record_offset(record)
            tombstone = self._incident_tombstones.get(event_id)
            if tombstone is not None:
                tombstone_epoch, tombstone_offset = tombstone
                if (offset <= tombstone_offset
                        or (tombstone_epoch is not None and epoch < tombstone_epoch)):
                    return
                self._incident_tombstones.pop(event_id, None)
            previous_version = self._incident_versions.get(event_id)
            if previous_version is not None and epoch < previous_version[0]:
                return
            if previous_version is not None and epoch == previous_version[0]:
                previous = self._incidents.get(event_id, {})
                if (str(message.get("source_poll_id") or "") <=
                        str(previous.get("source_poll_id") or "")):
                    return
            self._incidents[event_id] = copy.deepcopy(message)
            self._incident_versions[event_id] = (epoch, offset)
            self._incident_watermark = max(epoch, self._incident_watermark or epoch)

    def _on_journey(self, message, record):
        self._mark_message(JOURNEY_EVENTS_TOPIC, message, record)
        key = _record_key(record)
        with self._lock:
            self._journeys_seen = True
            if message is None:
                if not key:
                    LOG.warning("Ignoring journey tombstone without a Kafka key")
                    return
                self._journey_decisions.pop(key, None)
                self._journey_versions.pop(key, None)
                self._journey_tombstones[key] = (_record_epoch(record), _record_offset(record))
                return
            if not isinstance(message, dict) or not message.get("journey_id"):
                LOG.warning("Ignoring malformed journey event")
                return
            journey_id = str(message["journey_id"])
            epoch = self._message_epoch(message, "updated_at", "timestamp")
            if epoch is None:
                LOG.warning("Ignoring journey decision %s without a valid timestamp", journey_id)
                return
            offset = _record_offset(record)
            tombstone = self._journey_tombstones.get(journey_id)
            if tombstone is not None:
                tombstone_epoch, tombstone_offset = tombstone
                if (offset <= tombstone_offset
                        or (tombstone_epoch is not None and epoch < tombstone_epoch)):
                    return
                self._journey_tombstones.pop(journey_id, None)
            previous_version = self._journey_versions.get(journey_id)
            if previous_version is not None and epoch < previous_version[0]:
                return
            if previous_version is not None and epoch == previous_version[0]:
                previous = self._journey_decisions.get(journey_id, {})
                if int(message.get("tick") or 0) <= int(previous.get("tick") or 0):
                    return
            self._journey_decisions[journey_id] = copy.deepcopy(message)
            self._journey_versions[journey_id] = (epoch, offset)

    def raw_poll(self):
        with self._lock:
            return copy.deepcopy(self._raw_poll)

    def free_flow_by_junction(self):
        poll = self.raw_poll()
        if poll is None:
            return None
        values = {}
        for reading in poll.get("readings", []):
            try:
                speed = float(reading.get("freeFlowSpeed"))
            except (TypeError, ValueError):
                continue
            if speed > 0:
                values[str(reading.get("junction_id"))] = speed
        return values, poll.get("timestamp")

    def features(self):
        with self._lock:
            return copy.deepcopy(self._features)

    def forecast(self, horizon_min=None):
        with self._lock:
            envelope = copy.deepcopy(self._prediction)
        if envelope is None:
            return None
        forecasts = envelope.get("forecasts") or {}
        horizons = sorted(forecasts, key=lambda value: int(value))
        if not horizons:
            return None
        requested = str(int(horizon_min)) if horizon_min is not None else horizons[0]
        result = forecasts.get(requested)
        if result is None:
            return None
        result = copy.deepcopy(result)
        result.update({
            "poll_id": envelope.get("poll_id"),
            "timestamp": envelope.get("timestamp"),
            "made_at": envelope.get("made_at"),
            "successful_count": envelope.get("successful_count"),
            "expected_count": envelope.get("expected_count"),
            "imputed_junctions": envelope.get("imputed_junctions"),
            "_data_source": "kafka",
        })
        return result

    def horizons(self):
        with self._lock:
            forecasts = (self._prediction or {}).get("forecasts") or {}
            try:
                return sorted(int(value) for value in forecasts)
            except (TypeError, ValueError):
                return []

    def incidents(self):
        with self._lock:
            if not self._incident_seen:
                return None
            events = copy.deepcopy(list(self._incidents.values()))
            watermark = self._incident_watermark
        active = [event for event in events if event.get("status") != "resolved"]
        resolved = sorted((event for event in events if event.get("status") == "resolved"),
                          key=lambda event: event.get("updated_at") or "", reverse=True)
        active_stamps = [event.get("updated_at") or event.get("last_seen")
                         for event in active if event.get("updated_at") or event.get("last_seen")]
        if active_stamps:
            freshness_stamp = min(active_stamps)
        elif resolved:
            freshness_stamp = resolved[0].get("updated_at") or resolved[0].get("last_seen")
        elif watermark is not None:
            freshness_stamp = datetime.fromtimestamp(watermark, tz=timezone.utc).isoformat()
        else:
            freshness_stamp = None
        return {
            "record_type": "incident_snapshot",
            "schema_version": 1,
            "timestamp": freshness_stamp,
            "made_at": freshness_stamp,
            "poll_id": (active[0].get("source_poll_id") if active else
                        resolved[0].get("source_poll_id") if resolved else None),
            "model_mode": (active[0].get("model_mode") if active else
                           resolved[0].get("model_mode") if resolved else None),
            "sensor_coverage_pct": (active[0].get("sensor_coverage_pct") if active else
                                    resolved[0].get("sensor_coverage_pct") if resolved else None),
            "active_events": active,
            "recent_resolved": resolved[:MAX_RECENT_RESOLVED],
            "_data_source": "kafka",
        }

    def journey_decisions(self):
        with self._lock:
            return copy.deepcopy(self._journey_decisions), set(self._journey_tombstones), \
                self._journeys_seen

    def status(self, stale_after_min=10.0):
        with self._lock:
            topics = {}
            readiness = {
                RAW_TOPIC: self._raw_poll is not None,
                PREDICTIONS_TOPIC: self._prediction is not None,
                FEATURES_TOPIC: self._features is not None,
                CONGESTION_EVENTS_TOPIC: self._incident_seen,
                JOURNEY_EVENTS_TOPIC: self._journeys_seen,
            }
            for topic in TOPICS:
                item = dict(self._topic_status[topic])
                item.update({"cache_ready": readiness[topic],
                             "data_provenance": "kafka" if readiness[topic] else None})
                producer_time = _parse_timestamp(item.get("last_producer_timestamp"))
                if producer_time is None:
                    producer_time = _parse_timestamp(item.get("last_record_timestamp"))
                item["freshness"] = ("unknown" if producer_time is None else
                                     "fresh" if (datetime.now(timezone.utc) - producer_time)
                                     .total_seconds() <= float(stale_after_min) * 60.0
                                     else "stale")
                topics[topic] = item
            return {
                "mode": "kafka",
                "configured": bool(self.bootstrap_servers),
                "connected": bool(topics) and all(item["connected"]
                                                   for item in topics.values()),
                "subscribed_topics": [topic for topic in TOPICS if self.bootstrap_servers],
                "cache_ready": readiness,
                "topics": topics,
                "consumer_groups": {
                    topic: "%s-%s-%s" % (
                        GROUP_PREFIX, self.instance_id, topic.rsplit(".", 1)[-1])
                    for topic in TOPICS if self.bootstrap_servers
                },
            }
