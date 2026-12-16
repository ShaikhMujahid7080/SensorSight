"""Domain model for one AI4I machine record."""

from __future__ import annotations


class SensorReading:
    """A validated machine sensor reading and its failure labels."""

    def __init__(
        self, udi: int, product_id: str, product_type: str,
        air_temperature: float, process_temperature: float,
        rotational_speed: int, torque: float, tool_wear: int,
        failure_flags: dict[str, bool],
    ) -> None:
        self.udi = udi
        self.product_id = product_id
        self.product_type = product_type
        self.air_temperature = air_temperature
        self.process_temperature = process_temperature
        self.rotational_speed = rotational_speed
        self.torque = torque
        self.tool_wear = tool_wear
        self.failure_flags = failure_flags

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "SensorReading":
        """Build a reading from one CSV DictReader row."""
        flag_names = ("TWF", "HDF", "PWF", "OSF", "RNF")
        return cls(
            udi=int(row["UDI"]), product_id=row["Product ID"],
            product_type=row["Type"],
            air_temperature=float(row["Air temperature [K]"]),
            process_temperature=float(row["Process temperature [K]"]),
            rotational_speed=int(row["Rotational speed [rpm]"]),
            torque=float(row["Torque [Nm]"]),
            tool_wear=int(row["Tool wear [min]"]),
            failure_flags={name: row[name] == "1" for name in flag_names},
        )

    @property
    def failed(self) -> bool:
        """Whether the machine has any recorded failure label."""
        return any(self.failure_flags.values())

    @property
    def temp_difference(self) -> float:
        """Process temperature minus air temperature, in kelvin."""
        return self.process_temperature - self.air_temperature

    def __repr__(self) -> str:
        return (f"SensorReading(udi={self.udi}, product_id={self.product_id!r}, "
                f"type={self.product_type!r}, failed={self.failed})")
