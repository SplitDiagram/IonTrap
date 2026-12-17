# Ion Trap Automation — Architecture Guide

## 1. Project Overview

The goal is to develop a software application that assists researchers in preparing and isolating a single trapped ion.

The system will initially allow researchers to manually control the experiment through a GUI, capture camera images, analyse them and log observations. Later, image classification and experimental history can support increasingly intelligent, supervised automation.

**Main design principle:** Reuse the existing SLS laboratory software rather than rewriting it. Keep hardware control, experiment coordination and computer vision independent.

## 2. High-Level Architecture

```mermaid
flowchart TD
    GUI["Operator GUI"] --> CTRL["ExperimentController"]
    CTRL --> TRAP["TrapAdapter"]
    CTRL --> CAM["CameraAdapter"]
    CTRL --> LOG["ExperimentLogger"]
    CAM --> VISION["Vision Pipeline"]

    TRAP --> SIM["SimulatedTrapAdapter"]
    TRAP --> SLS["SLSTrapAdapter"]

    CAM --> SCAM["SimulatedCameraAdapter"]
    CAM --> ZWO["ZWOCameraAdapter"]
```

The GUI interacts with the `ExperimentController`, never directly with hardware.

The controller delegates operations to adapters, allowing simulated devices to be replaced with real hardware without changing the application workflow.

## 3. Classes and Responsibilities

| Class | Responsibility |
|---|---|
| `TrapAdapter` | Abstract interface defining laboratory setup and ablation operations |
| `SimulatedTrapAdapter` | Simulates the initial SLS workflow without hardware |
| `SLSTrapAdapter` | Future implementation wrapping existing SLS Python functions |
| `CameraAdapter` | Abstract interface for connecting and capturing images |
| `SimulatedCameraAdapter` | Returns saved images as simulated camera captures |
| `ZWOCameraAdapter` | Future implementation using the ZWO camera SDK |
| `CameraCapture` | Stores captured pixels, source ID and timestamp |
| `ExperimentState` | Defines the current stage of the experiment |
| `ExperimentEvent` | Records an action, timestamp, success and details |
| `ExperimentController` | Coordinates operations, enforces their order and records events |

### Why use abstract adapters?

Both simulated and real implementations provide the same operations.

For example:

```python
trap.connect()
trap.configure_channels()
trap.apply_idle_settings()
trap.prepare_ablation(config)
trap.execute_ablation(approval)
```

The controller doesn't need to know whether those calls are simulated or use real SLS hardware.

This keeps the application extensible, testable and independent of device-specific code.

## 4. SLS Workflow

Our initial `TrapAdapter` follows the existing laboratory notebook through the `#load with pattern` ablation stage.

```mermaid
flowchart TD
    A["DISCONNECTED"] -->|connect| B["CONNECTED"]
    B -->|configure_channels| C["CHANNELS_CONFIGURED"]
    C -->|apply_idle_settings| D["IDLE_READY"]
    D -->|prepare_ablation| E["ABLATION_PREPARED"]
    E -->|approved execution| D
    D -->|disconnect| A
```

| Operation | SLS notebook equivalent |
|---|---|
| `connect()` | Initialise `SLSPatGen` and connect to the device |
| `configure_channels()` | Define and assign `Pulse_Channel` objects |
| `apply_idle_settings()` | Set `Idle_Channel` parameters |
| `prepare_ablation()` | Prepare the loading sequence and pulse parameters |
| `execute_ablation()` | Start the prepared sequence after approval |
| `disconnect()` | Release the connection |

**Preparation and execution are separate:** preparing an ablation sequence must not automatically start it.

The simulated implementation records these actions without controlling physical equipment. Real operations require approved procedures and hardware safeguards.

## 5. Camera Architecture

```mermaid
flowchart TD
    A["ExperimentController"] --> B["CameraAdapter"]
    B --> C["Simulated Camera"]
    B --> D["ZWO Camera"]
    C --> E["CameraCapture"]
    D --> E
    E --> F["ImagePreprocessor"]
    F --> G["ImageFeatureExtractor"]
    G --> H["Ion Classifier — Future"]
```

The camera is responsible **only for acquiring image data**.

`CameraCapture` holds:
- `pixels`: original image array.
- `source_id`: image identifier.
- `captured_at`: acquisition timestamp.

Preprocessing, feature extraction and classification are performed separately.

This allows the same vision pipeline to work with saved images and future live camera frames.

## 6. ExperimentController

The `ExperimentController` acts as the central coordinator.

It is responsible for:

- Executing operations in the correct sequence.
- Delegating hardware commands to adapters.
- Checking operator approval before ablation.
- Capturing images through the camera adapter.
- Recording successful and failed operations.
- Tracking the experiment's current state.

It does **not** implement SLS commands, process images or make autonomous decisions.

### Example workflow

```python
controller.connect_trap()
controller.connect_camera()

controller.configure_channels()
controller.apply_idle_settings()

controller.prepare_ablation(config)
controller.execute_ablation(approval)

capture = controller.capture_image()
```

Each operation is recorded as an `ExperimentEvent`.

If an adapter operation fails, the controller records the failure. Trap-operation failures transition it to `FAULT`, because the hardware state can no longer be assumed.

A FAULT state requires appropriate recovery and verification; it does not mean the equipment has automatically been made safe.

## 7. Experiment Logging

The controller currently stores events in memory:

```python
ExperimentEvent(
    action="prepare_ablation",
    success=True,
    details={"pulse_count": 30},
)
```

Future SQLite logging will persist experiment history across application sessions.

Eventually, we want to collect:

**Observation → Action → New observation**

Alongside the camera settings, feature vector, operator approval and verified outcome.

This creates a dataset for evaluating classification and learning which approved experimental actions produce useful outcomes.

## 8. Future Automation

A future `TrapActions` class will implement approved procedures such as whittling, using low-level operations provided by the appropriate hardware adapters.

The `ExperimentController` will decide when to request those procedures and coordinate observation, approval and logging.

Initially, the scientist makes the decisions. Later, trained models can recommend actions based on previous observations and outcomes.

Automatic physical control must not be enabled without validated safety limits, recovery procedures and researcher approval.

## 9. Implementation Order

- [ ] `TrapAdapter` — Abstract hardware interface
- [ ] `SimulatedTrapAdapter` — Simulated SLS setup and ablation
- [ ] `CameraAdapter` and `CameraCapture` — Camera interface
- [ ] `SimulatedCameraAdapter` — Saved-image acquisition
- [ ] `ExperimentState` and `ExperimentEvent` — Workflow and event data
- [ ] `ExperimentController` — Central coordination
- [ ] `ExperimentLogger` — Persistent SQLite records
- [ ] `VisionService` — Connect capture to feature extraction
- [ ] GUI — Researcher-facing controls and diagnostics
- [ ] Approved real SLS/ZWO integrations
- [ ] Classification and supervised automation

## 10. Key Principles

- **Adapter = HOW:** Knows how to interact with a device.
- **Controller = WHEN:** Coordinates the experiment and its sequence.
- **State = WHERE:** Represents the current workflow stage.
- **Event = WHAT HAPPENED:** Records actions and outcomes.
- **Vision = WHAT WE SEE:** Processes images independently of hardware.
- **TrapActions = PROCEDURES:** Combines approved device operations into reusable experimental actions.
- **GUI = INTERFACE:** Lets the researcher observe, approve and control the workflow.

Keep each class focused on one responsibility. Start with simulation, preserve existing SLS code, and introduce real hardware integration only after its interfaces and safety requirements are verified.