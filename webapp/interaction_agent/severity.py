"""Interaction Agent incident-severity normalization, separate from congestion bands."""


def normalize_incident_severity(value):
    severity = str(value or "").strip().casefold().replace("_", "-")
    if severity in ("high", "heavy", "severe", "critical"):
        return "high"
    if severity in ("moderate", "medium"):
        return "moderate"
    if severity == "low":
        return "low"
    return "unknown"
