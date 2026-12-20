# Ion Trap Experiment Database — Architecture & Design

## 1. Purpose

The experiment database records the complete process of loading and isolating a single trapped ion.

Rather than only recording whether an attempt succeeded, we want to capture:

- **Initial conditions:** What were the experimental settings?
- **Actions:** What did the researcher change or execute?
- **Observations:** What did the camera show before and after an action?
- **Outcomes:** Did the experiment improve, fail or successfully isolate an ion?

Initially, everything is controlled manually through our GUI. Later, this history can be used to train models that identify patterns and recommend experimental adjustments.

**Core principle:** Record the experiment as it actually happened, including manual changes, failed actions and unknown values.

---

## 2. Database Structure

We'll use **SQLite**, a lightweight database stored in one local `.db` file.

Our initial design consists of six tables.

```mermaid
erDiagram
    SESSIONS ||--o{ ATTEMPTS : contains
    ATTEMPTS ||--o{ EVENTS : records
    EVENTS ||--o| OBSERVATIONS : produces
    EVENTS ||--o{ PARAMETER_VALUES : records
    PARAMETER_DEFINITIONS ||--o{ PARAMETER_VALUES : defines
```

### Relationship overview

| Table | Purpose | Relationship |
|---|---|---|
| `sessions` | One period of laboratory work | Contains multiple attempts |
| `attempts` | One effort to obtain a usable single ion | Belongs to one session |
| `events` | Chronological record of operations | Belongs to one attempt |
| `observations` | Camera images and analysis results | Linked to a capture event |
| `parameter_definitions` | Registry of experimental parameters | Defines each parameter |
| `parameter_values` | Parameter values recorded at a particular event | Links an event to a parameter |

The most important relationship is:

**Session → Attempt → Events → Observations / Parameter Values**

This allows us to reconstruct exactly what happened throughout an experiment.

---

## 3. Table Definitions

### Table 1 — `sessions`

Represents a period of laboratory work, such as one afternoon.

| Attribute | Type | Meaning |
|---|---|---|
| `session_id` | TEXT, PK | Unique session identifier |
| `operator` | TEXT | Researcher conducting the session |
| `started_at` | TEXT | UTC timestamp when the session started |
| `ended_at` | TEXT, nullable | UTC timestamp when it ended |
| `notes` | TEXT, nullable | Optional description |

**Example**

| session_id | operator | started_at | notes |
|---|---|---|---|
| S001 | Researcher A | 2026-12-20 14:00 | Afternoon ion-loading experiments |

A session can contain multiple attempts.

### Table 2 — `attempts`

Represents an attempt to load and isolate an ion.

An attempt can contain ablation, multiple adjustments and repeated observations.

| Attribute | Type | Meaning |
|---|---|---|
| `attempt_id` | TEXT, PK | Unique attempt identifier |
| `session_id` | TEXT, FK | Parent session |
| `started_at` | TEXT | Attempt start timestamp |
| `ended_at` | TEXT, nullable | Attempt completion timestamp |
| `outcome` | TEXT, nullable | SUCCESS, FAILED, ABORTED or INCOMPLETE |
| `notes` | TEXT, nullable | Researcher's comments |

**Example**

| attempt_id | session_id | outcome |
|---|---|---|
| A001 | S001 | SUCCESS |
| A002 | S001 | FAILED |

The researcher determines when an attempt begins or ends. We won't automatically assume every ablation starts a new attempt.

### Table 3 — `events`

The central table of the database.

Every meaningful operation or observation creates an event.

| Attribute | Type | Meaning |
|---|---|---|
| `event_id` | TEXT, PK | Unique event identifier |
| `attempt_id` | TEXT, FK | Attempt this event belongs to |
| `timestamp` | TEXT | UTC event timestamp |
| `event_type` | TEXT | Type of action or observation |
| `status` | TEXT | REQUESTED, COMPLETED, FAILED or UNVERIFIED |
| `details` | TEXT / JSON | Additional event-specific information |
| `parent_event_id` | TEXT, nullable FK | Optional grouping for multi-step procedures |

**Example**

| event_id | attempt_id | event_type | status |
|---|---|---|---|
| E001 | A001 | PARAMETERS_RECORDED | COMPLETED |
| E002 | A001 | ABLATION | COMPLETED |
| E003 | A001 | IMAGE_CAPTURED | COMPLETED |
| E004 | A001 | TRAP_DRIVE_ADJUSTMENT | COMPLETED |
| E005 | A001 | IMAGE_CAPTURED | COMPLETED |

The `details` field stores additional context without requiring a new table for each kind of action.

For example:

```json
{
  "procedure": "whittle_down",
  "operator": "Researcher A",
  "notes": "Temporary adjustment; restoration confirmed"
}
```

For multi-step procedures, child events can reference a parent event through `parent_event_id`.

### Table 4 — `observations`

Stores camera observation metadata and extracted features.

Each observation belongs to one capture event.

| Attribute | Type | Meaning |
|---|---|---|
| `observation_id` | TEXT, PK | Unique observation identifier |
| `event_id` | TEXT, FK, UNIQUE | Associated image-capture event |
| `image_path` | TEXT | Relative path to the stored image |
| `captured_at` | TEXT | Camera capture timestamp |
| `researcher_label` | TEXT, nullable | NONE, SINGLE, MULTIPLE, CLOUD or UNCERTAIN |
| `predicted_label` | TEXT, nullable | Future classifier prediction |
| `features` | TEXT / JSON, nullable | Extracted feature vector |
| `feature_version` | TEXT, nullable | Feature schema version |
| `analysis_config` | TEXT / JSON, nullable | Preprocessing and feature-extraction settings |

**Example**

| observation_id | event_id | researcher_label | predicted_label |
|---|---|---|---|
| O001 | E003 | MULTIPLE | NULL |
| O002 | E005 | SINGLE | NULL |

Camera images are stored outside SQLite. The database records their paths and analysis metadata.

A researcher label represents a separately recorded human assessment, not an automatically assumed ground truth.

### Table 5 — `parameter_definitions`

A registry of experimental parameters.

This allows us to add new parameters without changing the database structure.

| Attribute | Type | Meaning |
|---|---|---|
| `parameter_id` | TEXT, PK | Unique parameter name |
| `display_name` | TEXT | Human-readable name |
| `unit` | TEXT, nullable | Parameter unit |
| `data_type` | TEXT | INTEGER, FLOAT, BOOLEAN or TEXT |
| `description` | TEXT, nullable | What the parameter controls |

**Example**

| parameter_id | display_name | unit | data_type |
|---|---|---|---|
| ablation_pulses | Ablation pulses | pulses | INTEGER |
| trap_drive_amp | Trap-drive setting | TBD | FLOAT |
| waveplate_angle | Waveplate angle | degrees | FLOAT |
| electrode_x | X-field setting | TBD | FLOAT |

The actual units and supported controls must be verified against the laboratory equipment.

### Table 6 — `parameter_values`

Stores parameter measurements or settings associated with events.

| Attribute | Type | Meaning |
|---|---|---|
| `value_id` | TEXT, PK | Unique record identifier |
| `event_id` | TEXT, FK | Event at which the value was recorded |
| `parameter_id` | TEXT, FK | Which parameter was recorded |
| `value` | TEXT | Stored value, interpreted using `data_type` |
| `source` | TEXT | MANUAL, REQUESTED, DEVICE_READBACK or IMPORTED |

**Example**

| event_id | parameter_id | value | source |
|---|---|---|---|
| E001 | ablation_pulses | 30 | MANUAL |
| E001 | waveplate_angle | 42.0 | MANUAL |
| E001 | trap_drive_amp | 25 | MANUAL |
| E004 | trap_drive_amp | 21 | REQUESTED |
| E004 | trap_drive_amp | 25 | DEVICE_READBACK |

All numerical values above are illustrative, not recommended experimental settings.

**Important:** REQUESTED means the software asked for a setting; DEVICE_READBACK means a device reported a setting. We must not automatically treat requested values as applied or verified.

---

## 4. Example — Complete Experimental Attempt

Suppose a researcher performs one attempt:

```text
Session S001
│
└── Attempt A001
    │
    ├── E001: Initial parameters recorded
    │   ├── Ablation pulses = 30
    │   ├── Waveplate angle = 42°
    │   └── Trap drive = 25
    │
    ├── E002: Ablation executed
    │
    ├── E003: Image captured
    │   └── O001: Researcher labels MULTIPLE
    │
    ├── E004: Whittle-down procedure
    │   ├── Temporary trap-drive adjustment
    │   └── Restoration to previous setting
    │
    ├── E005: Image captured
    │   └── O002: Researcher labels SINGLE
    │
    └── E006: Attempt completed
        └── Outcome: SUCCESS
```

The researcher performs these operations through the GUI.

The application automatically records events and observations in chronological order.

### What can we learn from this?

We can reconstruct:

**Before:** Multiple-ion observation, initial experiment parameters.

**Action:** Approved whittle-down procedure and its recorded settings.

**After:** New observation labelled SINGLE.

Over many attempts, these records may help identify which approved procedures are associated with improved outcomes.

We must still account for other changes and time-dependent effects before interpreting those relationships as causal.

---

## 5. Python Interface — `ExperimentLogger`

The database will be managed through one class:

`src/logging/experiment_logger.py`

The exact API is still a design proposal, not implemented code.

### Starting an experiment

```python
logger = ExperimentLogger("data/experiments/experiments.db")

session_id = logger.start_session(
    operator="Researcher A",
    notes="Afternoon ion-loading experiment"
)

attempt_id = logger.start_attempt(session_id)
```

### Recording initial parameters

```python
logger.record_parameters(
    attempt_id=attempt_id,
    values={
        "ablation_pulses": 30,
        "waveplate_angle": 42.0,
        "trap_drive_amp": 25,
    },
    source="MANUAL"
)
```

This creates one event and multiple associated parameter-value records.

### Recording an action

```python
event_id = logger.record_event(
    attempt_id=attempt_id,
    event_type="ABLATION",
    status="COMPLETED",
    details={"approved": True}
)
```

In a real integration, the status must reflect what was actually verified rather than assuming execution succeeded.

### Recording an observation

```python
observation_id = logger.record_observation(
    attempt_id=attempt_id,
    capture=capture,
    features=features,
    researcher_label="MULTIPLE"
)
```

The logger stores the image, analysis metadata and linked capture event.

### Recording an adjustment

```python
logger.record_parameters(
    attempt_id=attempt_id,
    values={"trap_drive_amp": 21},
    source="REQUESTED"
)
```

Temporary procedures should record their complete sequence, including attempted restoration and any verification.

### Ending the experiment

```python
logger.end_attempt(
    attempt_id,
    outcome="SUCCESS"
)

logger.end_session(session_id)
```

The logger handles SQL internally. Neither the GUI nor `ExperimentController` should need to know the database tables.

---

## 6. Data Storage

SQLite stores structured experiment metadata.

Raw images are stored separately:

```text
data/
└── experiments/
    ├── experiments.db
    └── sessions/
        └── S001/
            └── A001/
                ├── O001.npy
                └── O002.npy
```

The database references relative paths, so it remains portable when moving the approved dataset as a whole.

Raw image values should be preserved without automatic normalisation or resizing.

The `analysis_config` and `feature_version` fields allow images to be reprocessed after improving the computer-vision pipeline.

Experimental data and hardware-specific information must remain in approved laboratory storage.

---

## 7. Integration with Our Application

```mermaid
flowchart TD
    GUI["Operator GUI"] --> CTRL["ExperimentController"]

    CTRL --> TRAP["TrapAdapter / TrapActions"]
    CTRL --> CAMERA["CameraAdapter"]
    CTRL --> VISION["VisionService"]
    CTRL --> LOGGER["ExperimentLogger"]

    LOGGER --> DB[("SQLite")]
    LOGGER --> IMAGES["Saved images"]
```

**Responsibilities**

- `ExperimentController` — Coordinates the experiment and calls the logger.
- `ExperimentLogger` — Stores and retrieves experimental records.
- `TrapAdapter` — Executes approved laboratory operations.
- `CameraAdapter` — Acquires images.
- `VisionService` — Produces image features and classifications.
- `GUI` — Allows the researcher to operate the system.

The database must also support manually performed actions, even when no hardware API is available.

---

## 8. Design Decisions

**Why SQLite?**

- No database server required.
- Stored in a single file.
- Built into Python through `sqlite3`.
- Easy to back up and inspect.
- Suitable for an initial single-computer laboratory application.

**Why separate sessions and attempts?**

One laboratory session can involve several loading attempts. Each attempt may contain many images and adjustments.

**Why use an event timeline?**

Different experimental procedures can be recorded consistently without creating a separate table for every possible action.

**Why use a parameter registry?**

New settings, such as laser power, electrode values or temperature, can be added without modifying the database schema.

**Why preserve manual values?**

Not all equipment is currently accessible through Python. Researcher-entered settings are still useful when their provenance is recorded.

**Why keep researcher labels separate from predictions?**

A classifier prediction is not ground truth. We need independently confirmed labels to evaluate and train models reliably.

---

## 9. Initial Scope and Future Extensions

**V1 — Implement first**

- Six SQLite tables.
- Start/end sessions and attempts.
- Record events and failures.
- Record flexible manual and device parameters.
- Save images and feature vectors.
- Store researcher labels.
- Retrieve an attempt's chronological history.

**Later**

- Automated SLS parameter readback.
- ELO/waveplate integration.
- Detailed procedure execution and recovery records.
- Camera acquisition settings and calibration metadata.
- Classifier prediction history and model versions.
- Export of ML-ready state/action/outcome datasets.
- Data-driven action recommendations.

## 10. Core Design Rules

1. **One session contains many attempts.**
2. **One attempt contains many events.**
3. **An event describes something that happened, was requested or failed.**
4. **Observations and parameter values belong to events.**
5. **Manual values and hardware-reported values must be distinguishable.**
6. **Raw images and analysis settings must be retained for reproducibility.**
7. **Historical records should not be silently overwritten.**
8. **New parameters should not require new database tables.**
9. **The database records evidence and history, not assumed experimental causality.**

The goal is a simple, understandable database that records enough detail to reconstruct a trapping attempt and eventually support learning from experimental experience.