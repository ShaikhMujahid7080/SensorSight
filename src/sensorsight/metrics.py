"""Custom summary metrics for AI4I sensor readings."""

from .models import SensorReading

FAILURE_TYPES = ("TWF", "HDF", "PWF", "OSF", "RNF")


def total_records(readings: list[SensorReading]) -> int:
    """Return the number of machine records."""
    return len(readings)


def unique_machine_count(readings: list[SensorReading]) -> int:
    """Count distinct product IDs using a set."""
    product_ids = {reading.product_id for reading in readings}
    return len(product_ids)


def failure_count(readings: list[SensorReading]) -> int:
    """Return the number of records with any failure label."""
    return len(list(filter(lambda reading: reading.failed, readings)))


def failure_rate(readings: list[SensorReading]) -> float:
    """Return the overall failure percentage."""
    return failure_count(readings) / len(readings) * 100 if readings else 0.0


def failure_rate_by_type(readings: list[SensorReading]) -> dict[str, float]:
    """Return failure percentage grouped by product type."""
    groups: dict[str, list[SensorReading]] = {}
    for reading in readings:
        groups.setdefault(reading.product_type, []).append(reading)
    return {
        product_type: len(list(filter(lambda r: r.failed, group))) / len(group) * 100
        for product_type, group in groups.items()
    }


def failure_type_counts(readings: list[SensorReading]) -> dict[str, int]:
    """Count positive labels for each failure mode."""
    return {
        failure_type: sum(reading.failure_flags[failure_type] for reading in readings)
        for failure_type in FAILURE_TYPES
    }


def sensor_statistics(readings: list[SensorReading]) -> dict[str, dict[str, float | tuple[float, float]]]:
    """Calculate min, max, and average for each sensor measurement."""
    sensors = {
        "Air temperature (K)": [r.air_temperature for r in readings],
        "Process temperature (K)": [r.process_temperature for r in readings],
        "Rotational speed (rpm)": [r.rotational_speed for r in readings],
        "Torque (Nm)": [r.torque for r in readings],
        "Tool wear (min)": [r.tool_wear for r in readings],
    }
    return {
        name: {"range": (min(values), max(values)), "average": sum(values) / len(values)}
        for name, values in sensors.items() if values
    }


def average_temperature_difference(readings: list[SensorReading]) -> float | None:
    """Return average process-air temperature difference, or None if empty."""
    return sum(r.temp_difference for r in readings) / len(readings) if readings else None


def high_risk_readings(readings: list[SensorReading]) -> list[SensorReading]:
    """Return records whose tool wear exceeds 200 minutes."""
    return [reading for reading in readings if reading.tool_wear > 200]


def top_torque_readings(readings: list[SensorReading], limit: int = 5) -> list[SensorReading]:
    """Return up to limit readings ordered by descending torque."""
    return sorted(readings, key=lambda reading: reading.torque, reverse=True)[:limit]


def build_summary(readings: list[SensorReading]) -> dict[str, object]:
    """Compute all Day 02 metrics and assemble them for reporting."""
    failed = list(filter(lambda reading: reading.failed, readings))
    healthy = [reading for reading in readings if not reading.failed]
    return {
        "total_records": total_records(readings),
        "unique_machines": unique_machine_count(readings),
        "failure_count": failure_count(readings),
        "failure_rate_percent": failure_rate(readings),
        "failure_rate_by_type": failure_rate_by_type(readings),
        "failure_type_counts": failure_type_counts(readings),
        "sensor_statistics": sensor_statistics(readings),
        "average_temp_difference_failed": average_temperature_difference(failed),
        "average_temp_difference_healthy": average_temperature_difference(healthy),
        "high_risk_count": len(high_risk_readings(readings)),
        "top_torque_readings": top_torque_readings(readings),
    }
