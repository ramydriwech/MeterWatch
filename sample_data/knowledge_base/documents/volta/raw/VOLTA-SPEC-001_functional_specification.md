# VOLTA-SPEC-001 Functional specification

> Fictional document written for the MeterWatch demo. It describes the expected
> behaviour of the VOLTA smart-meter product line (MX100 single-phase, MX300 three-phase).

## 1. Scope

This specification defines the event logs, load profiles and diagnostic behaviour that a
VOLTA meter shall expose to the head-end system. It is the reference used to decide
whether a sequence of events or a profile record is an anomaly.

## 2. Meter types

- **MX100** - single-phase residential meter.
- **MX300** - three-phase meter.

## 3. Event logs

Each log is a circular buffer of `[timestamp, code:name]` entries stored in insertion order.
Timestamps use the meter clock (`DD/MM/YYYY hh:mm:ss`).

### 3.1 Standard Event Log

| Code | Event | Meaning |
|---|---|---|
| 1 | Power Down | The meter detected the loss of supply voltage on all phases and is shutting down. |
| 2 | Power Up | Supply voltage is back and the meter restarted its metrology. |
| 4 | Clock adjusted (old date/time) | Time stamp before a clock adjustment. |
| 5 | Clock adjusted (new date/time) | Time stamp after a clock adjustment. |
| 6 | Clock invalid | The real-time clock lost its time reference. |
| 11 | Error register cleared | The error register was reset. |
| 12 | Program memory error | Checksum error detected in program memory. |
| 13 | RAM error | Self-test detected a RAM fault. |
| 14 | NV memory error | Non-volatile memory write or read failure. |
| 15 | Watchdog error | The firmware watchdog reset the microcontroller. |
| 16 | Measurement system error | The metrology chip reported an internal error. |
| 17 | Firmware ready for activation | A new firmware image was received and verified, waiting for activation. |
| 18 | Firmware activated | The new firmware image is running. |
| 21 | Power failure grid | Supply loss attributed to the distribution grid. |
| 68 | Firmware verification failed | The received firmware image failed the signature or CRC verification. |
| 200 | Configuration locally modified | A configuration object was written through the optical port. |

### 3.2 Fraud Event Log

| Code | Event | Meaning |
|---|---|---|
| 40 | Terminal cover removed | The terminal cover switch opened. |
| 41 | Terminal cover closed | The terminal cover switch closed. |
| 42 | Strong DC field detected | A strong magnetic field was detected near the meter. |
| 43 | No strong DC field anymore | The magnetic field disappeared. |
| 46 | Association authentication failure | A client failed to authenticate on a DLMS association. |

### 3.3 Power Quality Log

| Code | Event | Meaning |
|---|---|---|
| 76 | Under voltage L1 | Voltage on L1 dropped below 207 V (230 V - 10 %). |
| 79 | Over voltage L1 | Voltage on L1 exceeded 253 V (230 V + 10 %). |
| 82 | Missing voltage L1 | No voltage on L1. |
| 85 | Voltage L1 normal | Voltage on L1 is back inside the nominal range. |

### 3.4 Communication Log

| Code | Event | Meaning |
|---|---|---|
| 28 | Communication start on local interface | A session started on the optical port. |
| 29 | Communication end on local interface | The optical-port session ended. |
| 30 | Communication start on remote interface | A session with the head-end system started. |
| 31 | Communication end on remote interface | The head-end session ended. |

### 3.5 Disconnector Control Log

| Code | Event | Meaning |
|---|---|---|
| 60 | Manual disconnection | The customer opened the disconnector with the push button. |
| 61 | Manual connection | The customer closed the disconnector with the push button. |
| 62 | Remote disconnection | The head-end system opened the disconnector. |
| 63 | Remote connection | The head-end system closed the disconnector. |

### 3.6 Security Event Log

| Code | Event | Meaning |
|---|---|---|
| 225 | Successful authentication | A client authenticated successfully. |
| 226 | Authentication failure | A client failed to authenticate. |

## 4. Behavioural requirements

### 4.1 Power failure management

- **VOLTA-REQ-PWR-01** - Every Power Down (1) shall be followed by a Power Up (2) in the Standard Event Log once the supply is restored. Two consecutive Power Down events without a Power Up in between indicate a lost record.
- **VOLTA-REQ-PWR-02** - More than 5 Power Down (1) events within 15 minutes shall be considered supply instability (power flapping) and reported as an anomaly.
- **VOLTA-REQ-PWR-03** - On single-phase meters a Power Down (1) shall be accompanied by Missing voltage L1 (82) in the Power Quality Log, and the Power Up (2) by Voltage L1 normal (85).

### 4.2 Clock management

- **VOLTA-REQ-CLK-01** - The meter clock shall never move backwards except through a Clock adjusted (4) / Clock adjusted (5) pair. An event whose timestamp precedes the previous event without such a pair indicates a clock rollback.
- **VOLTA-REQ-CLK-02** - After Clock invalid (6) the meter shall be resynchronised (events 4/5) at the next remote communication session. Events time-stamped before 01/01/2015 are considered to have an invalid clock.

### 4.3 Firmware upgrade

- **VOLTA-REQ-FW-01** - Firmware ready for activation (17) shall be followed by Firmware activated (18) within 24 hours.
- **VOLTA-REQ-FW-02** - Firmware verification failed (68) is a critical error: the image is rejected, the meter keeps its previous firmware and the upgrade campaign shall be retried.

### 4.4 Self-diagnostics

- **VOLTA-REQ-SELF-01** - Self-check errors Program memory error (12), RAM error (13), NV memory error (14), Watchdog error (15) and Measurement system error (16) are critical and require a meter investigation.

### 4.5 Fraud detection

- **VOLTA-REQ-FRD-01** - Terminal cover removed (40) shall be followed by Terminal cover closed (41). A cover left open for more than one hour is a fraud suspicion.
- **VOLTA-REQ-FRD-02** - Strong DC field detected (42) is a fraud attempt and shall be reported to the revenue-protection team.

### 4.6 Security

- **VOLTA-REQ-SEC-01** - More than 3 Association authentication failure (46) events within one hour indicate a brute-force attempt; the association shall be locked.

### 4.7 Power quality

- **VOLTA-REQ-PQ-01** - The supply voltage shall stay within 230 V +/- 10 % (207 V to 253 V). Load profile values above 253 V are over-voltages and values below 207 V are under-voltages.

### 4.8 Load profiles

- **VOLTA-REQ-LP-01** - Load Profile 1 is captured every 15 minutes. Missing records (gaps in the Clock column) are only allowed during a recorded power outage.
- **VOLTA-REQ-LP-02** - Cumulative energy registers (Active Energy Import Total) shall never decrease between two consecutive records.

### 4.9 Communication

- **VOLTA-REQ-COM-01** - Each remote session start (30) shall be closed by a remote session end (31).

## 5. Load profiles

| Profile | Period | Columns |
|---|---|---|
| Load Profile With Period 1 | 15 min | Clock, LP1 Status, Average Active Import/Export Power (W) |
| Load Profile With Period 2 | 1 day | Clock, LP2 Status, Active Energy Import/Export Total (Wh) |
| Load Profile With Period 3 | 2 h | Clock, LP3 Status, Min/Max voltage L1 (V), Average Current L1 (A) |

Status bit `0x80` (128) means that the supply was down during the capture period.
