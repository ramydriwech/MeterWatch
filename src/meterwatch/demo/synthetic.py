"""Synthetic smart-meter exports with injected, labelled anomalies.

The generated JSON follows the structure of a head-end system export: one
record per meter with identity fields, event logs (``[timestamp, "code:name"]``
pairs), load profiles and registers. Every value is random; the ground truth of
each injected anomaly is returned next to the export so detection quality can
be measured.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from .catalog import (
    COMMUNICATION,
    DISCONNECTOR,
    FRAUD,
    LOGS,
    POWER_QUALITY,
    PRODUCT,
    SECURITY,
    STANDARD,
    event,
)

TS_FORMAT = "%d/%m/%Y %H:%M:%S"
INVALID_CLOCK_BASE = datetime(2000, 1, 1, 0, 0, 0)

LOG_SCENARIOS = (
    "power_flapping",
    "missing_power_up",
    "clock_rollback",
    "firmware_failure",
    "tamper",
    "auth_bruteforce",
    "self_test_error",
)
NON_LOG_SCENARIOS = ("over_voltage", "energy_register_decrease", "load_profile_gap")


@dataclass
class InjectedAnomaly:
    scenario: str
    block: str
    start: str
    end: str
    description: str
    rule_id: str

    def as_dict(self) -> dict[str, str]:
        return self.__dict__.copy()


@dataclass
class MeterExport:
    meter_id: str
    meter_type: str
    payload: list[dict[str, Any]]
    anomalies: list[InjectedAnomaly] = field(default_factory=list)

    @property
    def filename(self) -> str:
        return f"{self.meter_id}_{self.meter_type}_{PRODUCT}.json"

    def ground_truth(self) -> dict[str, Any]:
        return {
            "meter_id": self.meter_id,
            "meter_type": self.meter_type,
            "product": PRODUCT,
            "anomalies": [item.as_dict() for item in self.anomalies],
        }


class _Logs:
    def __init__(self) -> None:
        self.rows: dict[str, list[tuple[datetime, str]]] = {name: [] for name in LOGS}

    def add(self, when: datetime, code: int) -> None:
        definition = event(code)
        self.rows[definition.log].append((when, definition.label))

    def export(self) -> dict[str, list[list[str]]]:
        # Logs are stored newest-last like a meter buffer; entries inserted with a
        # wrong clock keep their insertion position, which is what makes a
        # rollback visible.
        return {
            name: [[when.strftime(TS_FORMAT), label] for when, label in rows]
            for name, rows in self.rows.items()
        }


def _fmt(when: datetime) -> str:
    return when.strftime(TS_FORMAT)


class MeterGenerator:
    """Build one meter export over ``days`` days starting at ``start``."""

    def __init__(
        self,
        meter_id: str,
        meter_type: str = "MX100",
        *,
        start: datetime = datetime(2026, 1, 5),
        days: int = 21,
        seed: int | None = None,
    ) -> None:
        self.meter_id = meter_id
        self.meter_type = meter_type
        self.start = start
        self.days = days
        self.rng = random.Random(seed)
        self.logs = _Logs()
        self.anomalies: list[InjectedAnomaly] = []
        self._outages: list[tuple[datetime, datetime]] = []
        self._timeline: list[tuple[datetime, str, Any]] = []

    # ------------------------------------------------------------------ normal
    def _normal_behaviour(self) -> None:
        rng = self.rng
        for day in range(self.days):
            midnight = self.start + timedelta(days=day)
            # Daily remote reading session.
            session = midnight + timedelta(hours=2, minutes=rng.randint(0, 50), seconds=rng.randint(0, 59))
            self._timeline.append((session, "session", rng.randint(60, 300)))
            # Occasional short outage.
            if rng.random() < 0.25:
                down = midnight + timedelta(hours=rng.randint(6, 22), minutes=rng.randint(0, 59), seconds=rng.randint(0, 59))
                self._timeline.append((down, "outage", rng.randint(40, 1800)))
            # Occasional voltage sag.
            if rng.random() < 0.15:
                sag = midnight + timedelta(hours=rng.randint(7, 21), minutes=rng.randint(0, 59))
                self._timeline.append((sag, "sag", rng.randint(20, 240)))
            # Rare field intervention.
            if rng.random() < 0.05:
                visit = midnight + timedelta(hours=rng.randint(9, 16), minutes=rng.randint(0, 59))
                self._timeline.append((visit, "visit", rng.randint(300, 1500)))

    def _emit_session(self, when: datetime, duration: int) -> None:
        self.logs.add(when, 30)
        self.logs.add(when + timedelta(seconds=2), 225)
        self.logs.add(when + timedelta(seconds=duration), 31)

    def _emit_outage(self, when: datetime, duration: int) -> None:
        self.logs.add(when, 1)
        self.logs.add(when, 21)
        self.logs.add(when, 82)
        up = when + timedelta(seconds=duration)
        self.logs.add(up, 2)
        self.logs.add(up, 85)
        self._outages.append((when, up))

    def _emit_sag(self, when: datetime, duration: int) -> None:
        self.logs.add(when, 76)
        self.logs.add(when + timedelta(seconds=duration), 85)

    def _emit_visit(self, when: datetime, duration: int) -> None:
        self.logs.add(when, 28)
        self.logs.add(when + timedelta(seconds=20), 40)
        self.logs.add(when + timedelta(seconds=90), 200)
        self.logs.add(when + timedelta(seconds=duration - 30), 41)
        self.logs.add(when + timedelta(seconds=duration), 29)

    # --------------------------------------------------------------- anomalies
    def _anchor(self, day: int, hour: int) -> datetime:
        return self.start + timedelta(days=day, hours=hour, minutes=self.rng.randint(0, 40), seconds=self.rng.randint(0, 59))

    def inject(self, scenario: str, *, day: int | None = None) -> None:
        day = self.rng.randint(2, self.days - 3) if day is None else day
        self._timeline.append((self._anchor(day, 14), f"anomaly:{scenario}", None))

    def _record(self, scenario: str, block: str, start: datetime, end: datetime, description: str, rule_id: str) -> None:
        self.anomalies.append(InjectedAnomaly(scenario, block, _fmt(start), _fmt(end), description, rule_id))

    def _emit_anomaly(self, scenario: str, when: datetime) -> None:
        rng = self.rng
        if scenario == "power_flapping":
            t = when
            for _ in range(rng.randint(7, 10)):
                self.logs.add(t, 1)
                self.logs.add(t, 21)
                t += timedelta(seconds=rng.randint(4, 25))
                self.logs.add(t, 2)
                t += timedelta(seconds=rng.randint(30, 110))
            self._record(scenario, STANDARD, when, t, "Burst of Power Down/Power Up pairs within a few minutes (supply instability).", "VOLTA-REQ-PWR-02")
        elif scenario == "missing_power_up":
            self.logs.add(when, 1)
            self.logs.add(when, 21)
            second = when + timedelta(hours=rng.randint(2, 5), minutes=rng.randint(0, 59))
            self.logs.add(second, 1)
            self.logs.add(second, 21)
            self.logs.add(second + timedelta(minutes=rng.randint(3, 20)), 2)
            self._record(scenario, STANDARD, when, second, "Two consecutive Power Down events without a Power Up in between.", "VOLTA-REQ-PWR-01")
        elif scenario == "clock_rollback":
            self.logs.add(when, 1)
            restart = INVALID_CLOCK_BASE + timedelta(seconds=rng.randint(5, 30))
            self.logs.add(restart, 2)
            self.logs.add(restart + timedelta(seconds=1), 6)
            self.logs.add(restart + timedelta(minutes=7), 30)
            self.logs.add(restart + timedelta(minutes=7, seconds=3), 225)
            resync = when + timedelta(hours=rng.randint(3, 6))
            self.logs.add(restart + timedelta(minutes=8), 4)
            self.logs.add(resync, 5)
            self.logs.add(resync + timedelta(seconds=40), 31)
            self._record(scenario, STANDARD, when, resync, "Clock invalid after restart: events stamped 01/01/2000 before resynchronisation.", "VOLTA-REQ-CLK-01")
        elif scenario == "firmware_failure":
            self.logs.add(when, 30)
            self.logs.add(when + timedelta(minutes=25), 17)
            failed = when + timedelta(hours=rng.randint(2, 6))
            self.logs.add(failed, 68)
            self.logs.add(failed + timedelta(minutes=1), 31)
            self._record(scenario, STANDARD, when, failed, "Firmware ready for activation followed by Firmware verification failed, never activated.", "VOLTA-REQ-FW-02")
        elif scenario == "tamper":
            self.logs.add(when, 40)
            self.logs.add(when + timedelta(minutes=rng.randint(2, 9)), 42)
            self.logs.add(when + timedelta(hours=rng.randint(20, 40)), 43)
            self._record(scenario, FRAUD, when, when + timedelta(hours=40), "Terminal cover removed and never closed, strong magnetic field detected.", "VOLTA-REQ-FRD-02")
        elif scenario == "auth_bruteforce":
            t = when
            for _ in range(rng.randint(8, 14)):
                self.logs.add(t, 46)
                self.logs.add(t + timedelta(seconds=1), 226)
                t += timedelta(seconds=rng.randint(15, 60))
            self._record(scenario, FRAUD, when, t, "Repeated association authentication failures within minutes (brute-force pattern).", "VOLTA-REQ-SEC-01")
        elif scenario == "self_test_error":
            self.logs.add(when, 14)
            self.logs.add(when + timedelta(seconds=rng.randint(5, 60)), 15)
            self.logs.add(when + timedelta(minutes=rng.randint(5, 30)), 15)
            self._record(scenario, STANDARD, when, when + timedelta(minutes=30), "NV memory error followed by repeated watchdog resets.", "VOLTA-REQ-SELF-01")
        else:
            raise ValueError(f"Unknown log scenario: {scenario}")

    # ---------------------------------------------------------- load profiles
    def _in_outage(self, when: datetime) -> bool:
        return any(down <= when < up for down, up in self._outages)

    def _load_profiles(self, non_log: set[str]) -> dict[str, Any]:
        rng = self.rng
        lp1: list[dict[str, Any]] = []
        lp3: list[dict[str, Any]] = []
        lp2: list[dict[str, Any]] = []
        energy = rng.randint(2_000_000, 9_000_000)
        gap_day = rng.randint(3, self.days - 3)
        gap_start = self.start + timedelta(days=gap_day, hours=9)
        gap_end = gap_start + timedelta(hours=6)
        over_day = rng.randint(3, self.days - 3)
        over_start = self.start + timedelta(days=over_day, hours=11)
        over_end = over_start + timedelta(hours=3)
        decrease_day = rng.randint(4, self.days - 2)

        t = self.start
        end = self.start + timedelta(days=self.days)
        while t < end:
            down = self._in_outage(t)
            missing = "load_profile_gap" in non_log and gap_start <= t < gap_end
            hour = t.hour + t.minute / 60
            demand = 120 + 900 * max(0.0, (1 - abs(hour - 19.5) / 5)) + 350 * max(0.0, (1 - abs(hour - 8) / 3))
            power = 0 if down else int(max(0, rng.gauss(demand, demand * 0.15)))
            if not missing:
                lp1.append({
                    "Clock": t.strftime("%Y-%m-%dT%H:%M:%S"),
                    "LP1 Status": 128 if down else 0,
                    "Average Active Import Power (+A) (W)": power,
                    "Average Active Export Power (-A) (W)": 0,
                })
            energy += int(power * 0.25)
            if t.minute == 0 and t.hour % 2 == 0:  # voltage profile every 2 hours
                over = "over_voltage" in non_log and over_start <= t < over_end
                base = 0.0 if down else rng.gauss(232.0, 2.5)
                lp3.append({
                    "Clock": t.strftime("%Y-%m-%dT%H:%M:%S"),
                    "LP3 Status": 128 if down else 0,
                    "Min voltage L1 (V)": round(max(0.0, base - rng.uniform(1, 6)), 2),
                    "Max voltage L1 (V)": round(base + (rng.uniform(22, 34) if over else rng.uniform(1, 6)), 2),
                    "Average Current L1 (A)": round(power / 230, 2),
                })
            if t.hour == 0 and t.minute == 0:
                value = energy
                if "energy_register_decrease" in non_log and (t - self.start).days == decrease_day:
                    value = energy - rng.randint(40_000, 120_000)
                lp2.append({
                    "Clock": t.strftime("%Y-%m-%dT%H:%M:%S"),
                    "LP2 Status": 0,
                    "Active Energy Import Total (Wh)": value,
                    "Active Energy Export Total (Wh)": 0,
                })
            t += timedelta(minutes=15)

        if "load_profile_gap" in non_log:
            self._record("load_profile_gap", "Load Profile With Period 1", gap_start, gap_end,
                         "Six hours of missing 15-minute records without any recorded outage.", "VOLTA-REQ-LP-01")
        if "over_voltage" in non_log:
            self._record("over_voltage", "Load Profile With Period 3", over_start, over_end,
                         "Maximum L1 voltage above 253 V for several hours.", "VOLTA-REQ-PQ-01")
        if "energy_register_decrease" in non_log:
            when = self.start + timedelta(days=decrease_day)
            self._record("energy_register_decrease", "Load Profile With Period 2", when, when,
                         "Cumulative Active Energy Import Total decreased between two daily records.", "VOLTA-REQ-LP-02")
        return {
            "Load Profile With Period 1": lp1,
            "Load Profile With Period 1 Total records number": len(lp1),
            "Load Profile With Period 2": lp2,
            "Load Profile With Period 2 Total records number": len(lp2),
            "Load Profile With Period 3": lp3,
            "Load Profile With Period 3 Total records number": len(lp3),
        }, energy

    # ------------------------------------------------------------------ build
    def build(self, *, log_scenarios: tuple[str, ...] = (), non_log_scenarios: tuple[str, ...] = ()) -> MeterExport:
        self._normal_behaviour()
        used_days: set[int] = set()
        for scenario in log_scenarios:
            day = self.rng.randint(2, self.days - 3)
            while day in used_days and len(used_days) < self.days - 5:
                day = self.rng.randint(2, self.days - 3)
            used_days.add(day)
            self.inject(scenario, day=day)

        for when, kind, payload in sorted(self._timeline, key=lambda item: item[0]):
            if kind == "session":
                self._emit_session(when, payload)
            elif kind == "outage":
                self._emit_outage(when, payload)
            elif kind == "sag":
                self._emit_sag(when, payload)
            elif kind == "visit":
                self._emit_visit(when, payload)
            elif kind.startswith("anomaly:"):
                self._emit_anomaly(kind.split(":", 1)[1], when)

        profiles, energy = self._load_profiles(set(non_log_scenarios))
        end = self.start + timedelta(days=self.days)
        record: dict[str, Any] = {
            "COSEM Logical Device Name": self.meter_id,
            "MeterType": self.meter_type,
            "Product": PRODUCT,
            "Date and Time": end.strftime("%d/%m/%Y %H:%M:%S"),
            "@timestamp": end.strftime("%Y-%m-%dT%H:%M:%S"),
            "App Fw Version": "02.14",
            "Mtr Fw Version": "01.07",
            "Active Energy Import": f"{energy} Wh",
            "Active Energy Export": "0 Wh",
            "Instantaneous Voltage L1": f"{self.rng.gauss(231, 2):.2f} V",
            "Instantaneous Current L1": f"{self.rng.uniform(0.2, 6):.2f} A",
            "Error Register": "0x00000000",
            "Alarm Register 1": "0x00000000",
            "Breaker Logical State": 1,
            "Current Tariff": 1,
            **self.logs.export(),
            **profiles,
        }
        return MeterExport(self.meter_id, self.meter_type, [record], self.anomalies)


def generate_meter(
    meter_id: str,
    meter_type: str = "MX100",
    *,
    log_scenarios: tuple[str, ...] = (),
    non_log_scenarios: tuple[str, ...] = (),
    days: int = 21,
    seed: int | None = None,
) -> MeterExport:
    unknown = set(log_scenarios) - set(LOG_SCENARIOS) | set(non_log_scenarios) - set(NON_LOG_SCENARIOS)
    if unknown:
        raise ValueError(f"Unknown scenarios: {sorted(unknown)}")
    return MeterGenerator(meter_id, meter_type, days=days, seed=seed).build(
        log_scenarios=log_scenarios, non_log_scenarios=non_log_scenarios
    )


# Meters shipped in sample_data/ and used by the hosted demo.
DEMO_METERS: tuple[dict[str, Any], ...] = (
    {"meter_id": "MTR1000000000101", "meter_type": "MX100", "seed": 101,
     "title": "Unstable supply",
     "log_scenarios": ("power_flapping", "missing_power_up"), "non_log_scenarios": ("over_voltage",)},
    {"meter_id": "MTR1000000000102", "meter_type": "MX100", "seed": 102,
     "title": "Firmware and clock faults",
     "log_scenarios": ("firmware_failure", "clock_rollback"), "non_log_scenarios": ("load_profile_gap",)},
    {"meter_id": "MTR1000000000103", "meter_type": "MX300", "seed": 103,
     "title": "Tampering and intrusion",
     "log_scenarios": ("tamper", "auth_bruteforce", "self_test_error"), "non_log_scenarios": ("energy_register_decrease",)},
    {"meter_id": "MTR1000000000104", "meter_type": "MX100", "seed": 104,
     "title": "Healthy reference meter",
     "log_scenarios": (), "non_log_scenarios": ()},
)


def demo_meters() -> list[tuple[dict[str, Any], MeterExport]]:
    return [
        (spec, generate_meter(spec["meter_id"], spec["meter_type"], seed=spec["seed"],
                              log_scenarios=spec["log_scenarios"], non_log_scenarios=spec["non_log_scenarios"]))
        for spec in DEMO_METERS
    ]


__all__ = [
    "COMMUNICATION", "DISCONNECTOR", "FRAUD", "LOG_SCENARIOS", "NON_LOG_SCENARIOS", "POWER_QUALITY",
    "SECURITY", "STANDARD", "DEMO_METERS", "InjectedAnomaly", "MeterExport", "MeterGenerator",
    "demo_meters", "generate_meter",
]
