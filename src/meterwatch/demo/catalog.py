"""Fictional event catalogue of the VOLTA smart-meter product line.

Event codes follow the public DLMS/COSEM (IDIS) numbering style so the data
looks realistic, but every name, description and rule here is written for this
demo. Nothing comes from a real vendor or utility specification.
"""

from __future__ import annotations

from dataclasses import dataclass

PRODUCT = "VOLTA"
METER_TYPES = {"MX100": "single-phase residential meter", "MX300": "three-phase meter"}


@dataclass(frozen=True)
class EventDef:
    code: int
    name: str
    log: str
    description: str
    causes: str
    impact: str
    objects: str = ""

    @property
    def label(self) -> str:
        return f"{self.code}:{self.name}"


STANDARD = "Standard Event Log"
FRAUD = "Fraud Event Log"
POWER_QUALITY = "Power Quality Log"
COMMUNICATION = "Communication Log"
DISCONNECTOR = "Disconnector Control Log"
SECURITY = "Security Event Log"

LOGS = (STANDARD, FRAUD, POWER_QUALITY, COMMUNICATION, DISCONNECTOR, SECURITY)

_EVENTS: tuple[EventDef, ...] = (
    # ---- Standard event log ------------------------------------------------
    EventDef(1, "Power Down", STANDARD,
             "The meter detected the loss of supply voltage on all phases and is shutting down.",
             "Grid outage, main breaker tripped, upstream fuse blown.",
             "A Power Up (2) must be recorded when supply returns. Two Power Down events without a Power Up in between indicate a lost record.",
             "Standard event log, power failure counters"),
    EventDef(2, "Power Up", STANDARD,
             "Supply voltage is back and the meter restarted its metrology.",
             "End of a grid outage or breaker re-closed.",
             "Closes the outage opened by the previous Power Down (1). Duration = Power Up time - Power Down time.",
             "Standard event log"),
    EventDef(4, "Clock adjusted (old date/time)", STANDARD,
             "Time stamp before a clock adjustment.",
             "Clock synchronisation by the head-end system or a local tool.",
             "Always logged together with event 5. Only a 4/5 pair may move the clock backwards.",
             "Clock object"),
    EventDef(5, "Clock adjusted (new date/time)", STANDARD,
             "Time stamp after a clock adjustment.",
             "Clock synchronisation by the head-end system or a local tool.",
             "Always logged together with event 4.",
             "Clock object"),
    EventDef(6, "Clock invalid", STANDARD,
             "The real-time clock lost its time reference.",
             "Long outage with depleted backup capacitor, RTC fault.",
             "Critical. Events logged until the next resynchronisation carry an unreliable timestamp (often 01/01/2000).",
             "Clock object, Error register bit 0"),
    EventDef(11, "Error register cleared", STANDARD,
             "The error register was reset.",
             "Maintenance action or head-end command.",
             "Informational.", "Error register"),
    EventDef(12, "Program memory error", STANDARD,
             "Checksum error detected in program memory.",
             "Corrupted firmware image, hardware defect.",
             "Critical. The meter must be investigated and probably replaced.", "Error register bit 8"),
    EventDef(13, "RAM error", STANDARD,
             "Self-test detected a RAM fault.",
             "Hardware defect.", "Critical. Measurement data may be unreliable.", "Error register bit 9"),
    EventDef(14, "NV memory error", STANDARD,
             "Non-volatile memory write or read failure.",
             "Flash wear-out, hardware defect.",
             "Critical. Billing and profile data may be lost.", "Error register bit 10"),
    EventDef(15, "Watchdog error", STANDARD,
             "The firmware watchdog reset the microcontroller.",
             "Firmware deadlock, electromagnetic disturbance.",
             "Critical when repeated.", "Error register bit 11"),
    EventDef(16, "Measurement system error", STANDARD,
             "The metrology chip reported an internal error.",
             "Hardware defect.", "Critical. Energy registers may be wrong.", "Error register bit 12"),
    EventDef(17, "Firmware ready for activation", STANDARD,
             "A new firmware image was received and verified, waiting for activation.",
             "Remote firmware upgrade campaign.",
             "Must be followed by Firmware activated (18) within 24 hours.", "Image transfer object"),
    EventDef(18, "Firmware activated", STANDARD,
             "The new firmware image is running.",
             "Activation of a verified image.", "Closes the upgrade started with event 17.", "Firmware version"),
    EventDef(21, "Power failure grid", STANDARD,
             "Supply loss attributed to the distribution grid.",
             "Recorded together with Power Down (1) when the outage is upstream of the meter.",
             "Informational, used for quality-of-supply statistics.", "Power failure counters"),
    EventDef(68, "Firmware verification failed", STANDARD,
             "The received firmware image failed the signature or CRC verification.",
             "Corrupted transfer, wrong image, tampering attempt.",
             "Critical. The image is rejected; the meter must keep its previous firmware and the campaign must be retried.",
             "Image transfer object"),
    EventDef(200, "Configuration locally modified", STANDARD,
             "A configuration object was written through the optical port.",
             "Field technician intervention.", "Informational, must match a work order.", "Configuration objects"),
    # ---- Fraud event log ----------------------------------------------------
    EventDef(40, "Terminal cover removed", FRAUD,
             "The terminal cover switch opened.",
             "Installation work or tampering attempt.",
             "Must be followed by Terminal cover closed (41). An open cover longer than one hour is a fraud suspicion.",
             "Fraud event log"),
    EventDef(41, "Terminal cover closed", FRAUD,
             "The terminal cover switch closed.", "End of installation work.", "Closes event 40.", "Fraud event log"),
    EventDef(42, "Strong DC field detected", FRAUD,
             "A strong magnetic field was detected near the meter.",
             "Magnet placed on the meter to slow down metering.",
             "Fraud attempt. Must be reported to the revenue-protection team.", "Fraud event log"),
    EventDef(43, "No strong DC field anymore", FRAUD,
             "The magnetic field disappeared.", "Magnet removed.", "Closes event 42.", "Fraud event log"),
    EventDef(46, "Association authentication failure", FRAUD,
             "A client failed to authenticate on a DLMS association.",
             "Wrong keys, misconfigured tool, brute-force attempt.",
             "More than 3 failures within one hour indicate a brute-force attempt.", "Security setup"),
    # ---- Power quality log --------------------------------------------------
    EventDef(76, "Under voltage L1", POWER_QUALITY,
             "Voltage on L1 dropped below 207 V (230 V - 10 %).",
             "Overloaded feeder, long line.", "Quality-of-supply indicator.", "Voltage thresholds"),
    EventDef(79, "Over voltage L1", POWER_QUALITY,
             "Voltage on L1 exceeded 253 V (230 V + 10 %).",
             "Transformer tap setting, neutral loss, distributed generation.",
             "Can damage customer equipment; must be investigated when sustained.", "Voltage thresholds"),
    EventDef(82, "Missing voltage L1", POWER_QUALITY,
             "No voltage on L1.", "Outage, blown fuse.", "Expected together with a Power Down on single-phase meters.",
             "Voltage thresholds"),
    EventDef(85, "Voltage L1 normal", POWER_QUALITY,
             "Voltage on L1 is back inside the nominal range.", "End of a voltage event.",
             "Closes events 76, 79 and 82.", "Voltage thresholds"),
    # ---- Communication log --------------------------------------------------
    EventDef(28, "Communication start on local interface", COMMUNICATION,
             "A session started on the optical port.", "Field intervention.", "Must be closed by event 29.",
             "Communication log"),
    EventDef(29, "Communication end on local interface", COMMUNICATION,
             "The optical-port session ended.", "End of field intervention.", "Closes event 28.", "Communication log"),
    EventDef(30, "Communication start on remote interface", COMMUNICATION,
             "A session with the head-end system started.", "Scheduled daily reading.", "Must be closed by event 31.",
             "Communication log"),
    EventDef(31, "Communication end on remote interface", COMMUNICATION,
             "The head-end session ended.", "End of reading.", "Closes event 30.", "Communication log"),
    # ---- Disconnector control log --------------------------------------------
    EventDef(60, "Manual disconnection", DISCONNECTOR,
             "The customer opened the disconnector with the push button.", "Customer action.",
             "Informational.", "Disconnect control object"),
    EventDef(61, "Manual connection", DISCONNECTOR,
             "The customer closed the disconnector with the push button.", "Customer action.",
             "Informational.", "Disconnect control object"),
    EventDef(62, "Remote disconnection", DISCONNECTOR,
             "The head-end system opened the disconnector.", "Unpaid bill, safety request.",
             "Must match a disconnection order.", "Disconnect control object"),
    EventDef(63, "Remote connection", DISCONNECTOR,
             "The head-end system closed the disconnector.", "Reconnection order.",
             "Must match a reconnection order.", "Disconnect control object"),
    # ---- Security event log --------------------------------------------------
    EventDef(225, "Successful authentication", SECURITY,
             "A client authenticated successfully.", "Normal head-end or tool session.", "Informational.",
             "Security setup"),
    EventDef(226, "Authentication failure", SECURITY,
             "A client failed to authenticate.", "Wrong keys or attack.", "See rule on repeated failures.",
             "Security setup"),
)

EVENTS: dict[int, EventDef] = {event.code: event for event in _EVENTS}


def event(code: int) -> EventDef:
    return EVENTS[code]


# Requirements of the fictional VOLTA functional specification. Each one is
# indexed as a "rule" document in the knowledge base.
RULES: tuple[dict[str, str], ...] = (
    {"id": "VOLTA-REQ-PWR-01", "section": "4.1 Power failure management",
     "requirement": "Every Power Down (1) shall be followed by a Power Up (2) in the Standard Event Log once the supply is restored. Two consecutive Power Down events without a Power Up in between indicate a lost record."},
    {"id": "VOLTA-REQ-PWR-02", "section": "4.1 Power failure management",
     "requirement": "More than 5 Power Down (1) events within 15 minutes shall be considered supply instability (power flapping) and reported as an anomaly."},
    {"id": "VOLTA-REQ-PWR-03", "section": "4.1 Power failure management",
     "requirement": "On single-phase meters a Power Down (1) shall be accompanied by Missing voltage L1 (82) in the Power Quality Log, and the Power Up (2) by Voltage L1 normal (85)."},
    {"id": "VOLTA-REQ-CLK-01", "section": "4.2 Clock management",
     "requirement": "The meter clock shall never move backwards except through a Clock adjusted (4) / Clock adjusted (5) pair. An event whose timestamp precedes the previous event without such a pair indicates a clock rollback."},
    {"id": "VOLTA-REQ-CLK-02", "section": "4.2 Clock management",
     "requirement": "After Clock invalid (6) the meter shall be resynchronised (events 4/5) at the next remote communication session. Events time-stamped before 01/01/2015 are considered to have an invalid clock."},
    {"id": "VOLTA-REQ-FW-01", "section": "4.3 Firmware upgrade",
     "requirement": "Firmware ready for activation (17) shall be followed by Firmware activated (18) within 24 hours."},
    {"id": "VOLTA-REQ-FW-02", "section": "4.3 Firmware upgrade",
     "requirement": "Firmware verification failed (68) is a critical error: the image is rejected, the meter keeps its previous firmware and the upgrade campaign shall be retried."},
    {"id": "VOLTA-REQ-SELF-01", "section": "4.4 Self-diagnostics",
     "requirement": "Self-check errors Program memory error (12), RAM error (13), NV memory error (14), Watchdog error (15) and Measurement system error (16) are critical and require a meter investigation."},
    {"id": "VOLTA-REQ-FRD-01", "section": "4.5 Fraud detection",
     "requirement": "Terminal cover removed (40) shall be followed by Terminal cover closed (41). A cover left open for more than one hour is a fraud suspicion."},
    {"id": "VOLTA-REQ-FRD-02", "section": "4.5 Fraud detection",
     "requirement": "Strong DC field detected (42) is a fraud attempt and shall be reported to the revenue-protection team."},
    {"id": "VOLTA-REQ-SEC-01", "section": "4.6 Security",
     "requirement": "More than 3 Association authentication failure (46) events within one hour indicate a brute-force attempt; the association shall be locked."},
    {"id": "VOLTA-REQ-PQ-01", "section": "4.7 Power quality",
     "requirement": "The supply voltage shall stay within 230 V +/- 10 % (207 V to 253 V). Load profile values above 253 V are over-voltages and values below 207 V are under-voltages."},
    {"id": "VOLTA-REQ-LP-01", "section": "4.8 Load profiles",
     "requirement": "Load Profile 1 is captured every 15 minutes. Missing records (gaps in the Clock column) are only allowed during a recorded power outage."},
    {"id": "VOLTA-REQ-LP-02", "section": "4.8 Load profiles",
     "requirement": "Cumulative energy registers (Active Energy Import Total) shall never decrease between two consecutive records."},
    {"id": "VOLTA-REQ-COM-01", "section": "4.9 Communication",
     "requirement": "Each remote session start (30) shall be closed by a remote session end (31)."},
)
