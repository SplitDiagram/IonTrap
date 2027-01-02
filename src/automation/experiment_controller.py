
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import Callable

from ..hardware.trap_adapter import TrapAdapter

from ..hardware.trap_controller import TrapController

from ..hardware.camera_adapter import (
    CameraAdapter,
    CameraCapture,
)

from ..hardware.simulated_trap import SimulatedTrapAdapter

from ..hardware.simulated_trap_controller import (
    SimulatedTrapController,
)

from ..hardware.simulated_camera import (
    SimulatedCameraAdapter,
)

from ..preprocessing.preprocessing_config import (
    PreprocessingConfig,
)

from ..preprocessing.image_preprocessor import (
    ImagePreprocessor,
)

from ..classification_system.feature_extraction.feature_extraction_config import (
    FeatureExtractionConfig,
)

from ..classification_system.feature_extraction.image_feature_extractor import (
    ImageFeatureExtractor,
)

from ..services.vision_service import VisionService

from ..database.experiment_logger import ExperimentLogger
from ..database.experiment_reader import ExperimentReader
from ..database.parameter_registry import ParameterRegistry

from ..database.parameter_definition import (
    ParameterRole,
    ParameterValue,
)

from ..database.experiment_records import (
    SessionMode,
    AttemptOutcome,
    ExperimentPhase,
    EventStatus,
    ParameterSource,
    ParameterEntry,
    IonLabel,
    LabelStatus,
)

from .experiment_state import ExperimentState


class ExperimentController:
    """
    Coordinates an ion-trapping experiment.

    Provides a simple interface for the GUI to manage
    experiments, control simulated equipment, capture
    observations and record experimental history.

    Stage 6 supports simulated equipment only.
    """

    def __init__(
        self,
        trap: TrapAdapter,
        trap_controller: TrapController,
        camera: CameraAdapter,
        logger: ExperimentLogger,
        reader: ExperimentReader,
        registry: ParameterRegistry,
        preprocessing_config: PreprocessingConfig,
        feature_config: FeatureExtractionConfig,
    ) -> None:

        self._trap = trap
        self._trap_controller = trap_controller
        self._camera = camera

        self._logger = logger
        self._reader = reader
        self._registry = registry

        self._preprocessing_config = deepcopy(
            preprocessing_config
        )

        self._feature_config = deepcopy(
            feature_config
        )

        self._session_id: str | None = None
        self._attempt_id: str | None = None

        self._state = ExperimentState.DISCONNECTED

        self._camera_connected = False
        self._trap_connected = False

        self._latest_observation_id: str | None = None
        self._pending_action_id: str | None = None

        # Stage 6 is deliberately simulation-only.
        # Real equipment integration will be enabled
        # separately after laboratory validation.
        if not isinstance(trap, SimulatedTrapAdapter):
            raise TypeError(
                "Stage 6 requires a simulated loading adapter"
            )

        if not isinstance(
            trap_controller,
            SimulatedTrapController,
        ):
            raise TypeError(
                "Stage 6 requires a simulated trap controller"
            )

        if not isinstance(
            camera,
            SimulatedCameraAdapter,
        ):
            raise TypeError(
                "Stage 6 requires a simulated camera"
            )

    # ==================================================
    # 1. Public application state
    # ==================================================

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def attempt_id(self) -> str | None:
        return self._attempt_id

    @property
    def state(self) -> ExperimentState:
        return self._state

    @property
    def camera_connected(self) -> bool:
        return self._camera_connected

    @property
    def trap_connected(self) -> bool:
        return self._trap_connected

    @property
    def latest_observation_id(self) -> str | None:
        return self._latest_observation_id

    @property
    def pending_action_id(self) -> str | None:
        return self._pending_action_id

    @property
    def analysis_roi(self):
        return self._preprocessing_config.roi

    # ==================================================
    # 2. Session and attempt management
    # ==================================================

    def start_session(
        self,
        operator: str,
        notes: str | None = None,
    ) -> str:
        """Start a new simulated experiment session."""

        if self._session_id is not None:
            raise RuntimeError(
                "A session is already active"
            )

        self._session_id = self._logger.start_session(
            operator=operator,
            mode=SessionMode.SIMULATED,
            notes=notes,
        )

        return self._session_id

    def end_session(self) -> None:
        """Finish the active session."""

        if self._session_id is None:
            raise RuntimeError("No active session")

        self._logger.end_session(
            self._session_id
        )

        self._session_id = None

    def start_attempt(
        self,
        notes: str | None = None,
    ) -> str:
        """Start a new attempt within the active session."""

        if self._session_id is None:
            raise RuntimeError(
                "Start a session first"
            )

        if self._attempt_id is not None:
            raise RuntimeError(
                "An attempt is already active"
            )

        if self._state == ExperimentState.FAULT:
            raise RuntimeError(
                "Resolve the equipment fault before "
                "starting another attempt"
            )

        self._attempt_id = self._logger.start_attempt(
            session_id=self._session_id,
            notes=notes,
        )

        self._latest_observation_id = None
        self._pending_action_id = None

        return self._attempt_id

    def end_attempt(
        self,
        outcome: AttemptOutcome,
        notes: str | None = None,
    ) -> None:
        """Finish the current experimental attempt."""

        attempt_id = self._require_attempt()

        if self._pending_action_id is not None:
            raise RuntimeError(
                "Assess or dismiss the pending action first"
            )

        if self._state == ExperimentState.ABLATION_PREPARED:
            raise RuntimeError(
                "A loading sequence is still prepared"
            )

        self._logger.end_attempt(
            attempt_id=attempt_id,
            outcome=outcome,
            notes=notes,
        )

        self._attempt_id = None
        self._latest_observation_id = None

    # ==================================================
    # 3. Equipment connection management
    # ==================================================

    def connect_trap(self) -> None:
        """Connect the loading adapter."""

        if self._trap_connected:
            return

        self._trap.connect()

        self._trap_connected = True
        self._state = ExperimentState.CONNECTED

    def disconnect_trap(self) -> None:
        """Disconnect the loading adapter."""

        if not self._trap_connected:
            return

        try:
            self._trap.disconnect()

        except Exception:
            self._state = ExperimentState.FAULT
            raise

        self._trap_connected = False
        self._state = ExperimentState.DISCONNECTED

    def connect_camera(self) -> None:
        """Connect the camera."""

        if self._camera_connected:
            return

        self._camera.connect()

        self._camera_connected = True

    def disconnect_camera(self) -> None:
        """Disconnect the camera."""

        if not self._camera_connected:
            return

        self._camera.disconnect()

        self._camera_connected = False

    # ==================================================
    # 4. Loading and ablation
    # ==================================================

    def configure_channels(self) -> None:
        """Configure the existing loading channels."""

        self._run_loading_step(
            event_type="CHANNELS_CONFIGURED",
            phase=ExperimentPhase.SETUP,
            expected_state=ExperimentState.CONNECTED,
            next_state=ExperimentState.CHANNELS_CONFIGURED,
            operation=self._trap.configure_channels,
        )

    def apply_idle_settings(self) -> None:
        """Apply the loading adapter's idle configuration."""

        self._run_loading_step(
            event_type="IDLE_SETTINGS_APPLIED",
            phase=ExperimentPhase.SETUP,
            expected_state=ExperimentState.CHANNELS_CONFIGURED,
            next_state=ExperimentState.IDLE_READY,
            operation=self._trap.apply_idle_settings,
        )

    def prepare_ablation(self, config) -> str:
        """Prepare and record the simulated loading sequence."""

        pulse_count = self._registry.validate_value(
            "ablation_pulses",
            config.pulse_count,
        )

        self._require_no_pending_action()

        return self._run_loading_step(
            event_type="ABLATION_PREPARED",
            phase=ExperimentPhase.ABLATION,
            expected_state=ExperimentState.IDLE_READY,
            next_state=ExperimentState.ABLATION_PREPARED,
            operation=lambda: self._trap.prepare_ablation(
                config
            ),
            parameters=(
                ParameterEntry(
                    parameter_id="ablation_pulses",
                    value=pulse_count,
                    source=ParameterSource.CONFIGURATION,
                ),
            ),
        )

    def execute_ablation(self, approval) -> str:
        """
        Execute the simulated loading sequence.

        Returns its request event identifier so an after
        observation can be associated with it.
        """

        self._require_no_pending_action()

        if getattr(approval, "approved", False) is not True:
            raise ValueError(
                "Ablation requires operator approval"
            )

        operator = getattr(approval, "operator", None)

        if not isinstance(operator, str) or not operator.strip():
            raise ValueError(
                "Approval requires an operator identifier"
            )

        action_id = self._run_loading_step(
            event_type="ABLATION_EXECUTED",
            phase=ExperimentPhase.ABLATION,
            expected_state=ExperimentState.ABLATION_PREPARED,
            next_state=ExperimentState.IDLE_READY,
            operation=lambda: self._trap.execute_ablation(
                approval
            ),
            before_observation_id=self._latest_observation_id,
            details={
                "approved": True,
                "approved_by": operator,
            },
            assess_after=True,
        )

        return action_id

    # ==================================================
    # 5. Manual parameters and measurements
    # ==================================================

    def record_initial_parameters(
        self,
        values: dict[str, ParameterValue],
    ) -> str:
        """Record researcher-reported initial conditions."""

        attempt_id = self._require_attempt()

        entries = []

        for parameter_id, value in values.items():

            # An unmeasured value must not become zero.
            if value is None:
                continue

            definition = self._registry.get(
                parameter_id
            )

            if definition.role == ParameterRole.MEASUREMENT:
                raise ValueError(
                    "Use record_measurement for measurements"
                )

            source = (
                ParameterSource.CONFIGURATION
                if definition.role == ParameterRole.CONFIGURATION
                else ParameterSource.MANUAL
            )

            entries.append(
                ParameterEntry(
                    parameter_id=parameter_id,
                    value=value,
                    source=source,
                )
            )

        return self._logger.record_parameters(
            attempt_id=attempt_id,
            phase=ExperimentPhase.SETUP,
            parameters=entries,
            details={
                "description": "Initial experimental conditions"
            },
        )

    def record_manual_parameter(
        self,
        parameter_id: str,
        value: ParameterValue,
        phase: ExperimentPhase = ExperimentPhase.ISOLATION,
        notes: str | None = None,
    ) -> str:
        """
        Record a setting reported by the researcher.

        Does not modify equipment.
        """

        attempt_id = self._require_attempt()

        definition = self._registry.get(parameter_id)

        if definition.role == ParameterRole.MEASUREMENT:
            raise ValueError(
                "Use record_measurement for measurements"
            )

        return self._logger.record_parameters(
            attempt_id=attempt_id,
            phase=phase,
            parameters=(
                ParameterEntry(
                    parameter_id=parameter_id,
                    value=value,
                    source=ParameterSource.MANUAL,
                ),
            ),
            parent_event_id=self._pending_action_id,
            details={
                "notes": notes,
                "manual_entry": True,
            },
        )

    def record_measurement(
        self,
        parameter_id: str,
        value: ParameterValue,
        phase: ExperimentPhase,
        measured_at: datetime | None = None,
        notes: str | None = None,
    ) -> str:
        """Record a manually observed measurement."""

        return self._logger.record_measurement(
            attempt_id=self._require_attempt(),
            phase=phase,
            parameter_id=parameter_id,
            value=value,
            source=ParameterSource.MANUAL,
            measured_at=measured_at,
            parent_event_id=self._pending_action_id,
            details={
                "notes": notes,
            },
        )

    def record_ablation_current(
        self,
        current_na: float,
        measured_at: datetime | None = None,
        notes: str | None = None,
        action_id: str | None = None,
    ) -> str:
        """Record a manual current reading for an ablation in the active attempt."""

        attempt_id = self._require_attempt()

        if action_id is None:
            action_id = self._pending_action_id

        if action_id is None:
            raise RuntimeError(
                "Select the associated ablation action"
            )

        timeline = self._reader.get_attempt_timeline(attempt_id)
        action = next(
            (
                entry.event
                for entry in timeline
                if entry.event.event_id == action_id
            ),
            None,
        )

        if (
            action is None
            or action.event_type != "ABLATION_EXECUTED"
            or action.status != EventStatus.REQUESTED
        ):
            raise ValueError(
                "Select an ablation execution request from the active attempt"
            )

        return self._logger.record_measurement(
            attempt_id=attempt_id,
            parameter_id="ablation_current",
            value=current_na,
            phase=ExperimentPhase.ABLATION,
            source=ParameterSource.MANUAL,
            measured_at=measured_at,
            parent_event_id=action_id,
            details={"notes": notes},
        )

    # ==================================================
    # 6. Experimental parameter controls
    # ==================================================

    def set_trap_drive(
        self,
        value: float,
    ) -> str:

        return self._adjust_parameter(
            parameter_id="trap_drive_amp",
            value=value,
            setter=self._trap_controller.set_trap_drive,
            getter=self._trap_controller.get_trap_drive,
        )

    def set_fdt_amplitude(
        self,
        value: float,
    ) -> str:

        return self._adjust_parameter(
            parameter_id="fdt_amplitude",
            value=value,
            setter=self._trap_controller.set_fdt_amplitude,
            getter=self._trap_controller.get_fdt_amplitude,
        )

    def set_ndt_amplitude(
        self,
        value: float,
    ) -> str:

        return self._adjust_parameter(
            parameter_id="ndt_amplitude",
            value=value,
            setter=self._trap_controller.set_ndt_amplitude,
            getter=self._trap_controller.get_ndt_amplitude,
        )

    def set_endcap(
        self,
        electrode: int,
        voltage: float,
    ) -> str:

        if type(electrode) is not int or electrode not in (1, 2):
            raise ValueError("Endcap must be 1 or 2")

        return self._adjust_parameter(
            parameter_id=f"endcap_{electrode}",
            value=voltage,
            setter=lambda value: (
                self._trap_controller.set_endcap(
                    electrode,
                    value,
                )
            ),
            getter=lambda: (
                self._trap_controller.get_endcap(
                    electrode
                )
            ),
        )

    # ==================================================
    # 7. Camera acquisition
    # ==================================================

    def capture_image(self) -> CameraCapture:
        """
        Acquire a raw frame for live viewing.

        Does not analyse or persist the frame.
        """

        if not self._camera_connected:
            raise RuntimeError(
                "Camera is not connected"
            )

        return self._camera.capture_image()

    # ==================================================
    # 8. Scientific observation recording
    # ==================================================

    def set_analysis_roi(
        self,
        roi: tuple[int, int, int, int] | None,
    ) -> None:
        """
        Change the software analysis ROI.

        The original camera frame is not cropped.
        None selects full-frame analysis.
        """

        self._preprocessing_config = replace(
            self._preprocessing_config,
            roi=roi,
        )

    def capture_observation(
        self,
        capture: CameraCapture | None = None,
        phase: ExperimentPhase = ExperimentPhase.ISOLATION,
        notes: str | None = None,
    ) -> str:
        """
        Analyse and store an original camera frame.

        When a capture is supplied, the exact supplied
        frame is used rather than acquiring another one.
        """

        attempt_id = self._require_attempt()

        if capture is None:
            capture = self.capture_image()

        observation_id = self._save_observation(
            attempt_id=attempt_id,
            capture=capture,
            phase=phase,
            notes=notes,
        )

        self._latest_observation_id = observation_id

        return observation_id

    def capture_after_observation(
        self,
        action_id: str,
        capture: CameraCapture | None = None,
        notes: str | None = None,
    ) -> str:
        """
        Capture the result of a pending intervention.

        Links its before and after observations using
        the existing event relationships.
        """

        attempt_id = self._require_attempt()

        if action_id != self._pending_action_id:
            raise ValueError(
                "Action is not the current pending intervention"
            )

        timeline = self._reader.get_attempt_timeline(
            attempt_id
        )

        events = {
            entry.event.event_id: entry.event
            for entry in timeline
        }

        action = events[action_id]

        results = [
            event
            for event in events.values()
            if event.parent_event_id == action_id
            and event.event_type == "ACTION_RESULT"
        ]

        if len(results) != 1:
            raise RuntimeError(
                "Action does not have a recorded result"
            )

        result = results[0]

        existing = [
            observation
            for observation in self._reader.list_observations(
                attempt_id
            )
            if events[observation.event_id].parent_event_id
            == action_id
        ]

        if existing:
            raise RuntimeError(
                "An after observation already exists. "
                "Use complete_assessment() to finish recording."
            )

        if capture is None:
            capture = self.capture_image()

        if capture.captured_at.utcoffset() is None:
            raise ValueError(
                "Capture timestamp must be timezone-aware"
            )

        if capture.captured_at <= result.timestamp:
            raise ValueError(
                "Capture a fresh frame after the action result"
            )

        observation_id = self._save_observation(
            attempt_id=attempt_id,
            capture=capture,
            phase=action.phase,
            parent_event_id=action_id,
            notes=notes,
        )

        self._latest_observation_id = observation_id

        self.complete_assessment(
            action_id,
            observation_id,
            notes=notes,
        )

        return observation_id

    def complete_assessment(
        self,
        action_id: str,
        observation_id: str,
        notes: str | None = None,
    ) -> str:
        """Associate an already saved after observation."""

        attempt_id = self._require_attempt()

        if action_id != self._pending_action_id:
            raise ValueError("Action is not pending")

        timeline = self._reader.get_attempt_timeline(
            attempt_id
        )

        events = {
            entry.event.event_id: entry.event
            for entry in timeline
        }

        action = events[action_id]

        observation = self._reader.get_observation(
            observation_id
        )

        if observation.attempt_id != attempt_id:
            raise ValueError(
                "Observation belongs to another attempt"
            )

        capture_event = events[observation.event_id]

        if capture_event.parent_event_id != action_id:
            raise ValueError(
                "Observation does not belong to this action"
            )

        assessment_id = self._logger.record_event(
            attempt_id=attempt_id,
            phase=ExperimentPhase.ASSESSMENT,
            event_type="ACTION_ASSESSED",
            status=EventStatus.COMPLETED,
            parent_event_id=action_id,
            before_observation_id=action.before_observation_id,
            after_observation_id=observation_id,
            details={
                "notes": notes,
                "assessment": "observation_linked",
            },
        )

        self._pending_action_id = None

        return assessment_id

    def dismiss_pending_action(
        self,
        reason: str,
    ) -> None:
        """
        Finish tracking an intervention without an
        after observation, preserving the reason.
        """

        attempt_id = self._require_attempt()

        if self._pending_action_id is None:
            raise RuntimeError("No pending action")

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A reason is required")

        self._logger.record_event(
            attempt_id=attempt_id,
            phase=ExperimentPhase.ASSESSMENT,
            event_type="ACTION_ASSESSMENT_SKIPPED",
            status=EventStatus.UNVERIFIED,
            parent_event_id=self._pending_action_id,
            details={"reason": reason},
        )

        self._pending_action_id = None

    # ==================================================
    # 9. Researcher classification
    # ==================================================

    def label_observation(
        self,
        observation_id: str,
        label: IonLabel | None,
        label_status: LabelStatus = LabelStatus.VISUAL_ESTIMATE,
        notes: str | None = None,
        labelled_by: str | None = None,
    ) -> str:

        return self._logger.label_observation(
            observation_id=observation_id,
            label=label,
            label_status=label_status,
            notes=notes,
            labelled_by=labelled_by,
        )

    # ==================================================
    # 10. Experiment history
    # ==================================================

    def get_timeline(
        self,
        attempt_id: str | None = None,
    ):

        return self._reader.get_attempt_timeline(
            attempt_id or self._require_attempt()
        )

    def get_observations(
        self,
        attempt_id: str | None = None,
    ):

        return self._reader.list_observations(
            attempt_id or self._require_attempt()
        )

    def get_latest_parameters(
        self,
        attempt_id: str | None = None,
    ):

        return self._reader.get_latest_known_parameters(
            attempt_id or self._require_attempt()
        )

    def get_latest_measurements(
        self,
        attempt_id: str | None = None,
    ):

        return self._reader.get_latest_measurements(
            attempt_id or self._require_attempt()
        )

    # ==================================================
    # 11. Internal coordination helpers
    # ==================================================

    def _require_attempt(self) -> str:

        if self._attempt_id is None:
            raise RuntimeError(
                "No active experimental attempt"
            )

        return self._attempt_id

    def _require_no_pending_action(self) -> None:

        if self._pending_action_id is not None:
            raise RuntimeError(
                "Capture or dismiss the previous action's "
                "result before starting another action"
            )

    def _run_loading_step(
        self,
        event_type: str,
        phase: ExperimentPhase,
        expected_state: ExperimentState,
        next_state: ExperimentState,
        operation: Callable,
        parameters: tuple[ParameterEntry, ...] = (),
        before_observation_id: str | None = None,
        details: dict | None = None,
        assess_after: bool = False,
    ) -> str:
        """Execute and record a simulated loading operation."""

        attempt_id = self._require_attempt()

        if self._state != expected_state:
            raise RuntimeError(
                f"Expected {expected_state.value}, "
                f"got {self._state.value}"
            )

        request_id = self._logger.record_event(
            attempt_id=attempt_id,
            phase=phase,
            event_type=event_type,
            status=EventStatus.REQUESTED,
            parameters=parameters,
            before_observation_id=before_observation_id,
            details=details,
        )

        try:

            operation()

        except Exception as error:

            self._latest_observation_id = None
            self._state = ExperimentState.FAULT

            self._logger.record_event(
                attempt_id=attempt_id,
                phase=phase,
                event_type="ACTION_RESULT",
                status=EventStatus.FAILED,
                parent_event_id=request_id,
                details={
                    "error": str(error),
                    "simulated": True,
                },
            )

            raise

        self._state = next_state

        try:

            self._logger.record_event(
                attempt_id=attempt_id,
                phase=phase,
                event_type="ACTION_RESULT",
                status=EventStatus.COMPLETED,
                parent_event_id=request_id,
                details={
                    "simulated": True,
                },
            )

        except Exception:

            # The adapter operation already returned.
            # Do not retry it automatically.
            self._latest_observation_id = None
            self._state = ExperimentState.FAULT

            raise

        if assess_after:
            self._pending_action_id = request_id
            self._latest_observation_id = None

        return request_id

    def _adjust_parameter(
        self,
        parameter_id: str,
        value: float,
        setter: Callable,
        getter: Callable,
    ) -> str:
        """
        Validate, execute and record a simulated adjustment.

        Requested and reported values are separate records.
        """

        attempt_id = self._require_attempt()

        self._require_no_pending_action()

        if self._state != ExperimentState.IDLE_READY:
            raise RuntimeError(
                "Trap must be ready for adjustments"
            )

        value = self._registry.validate_value(
            parameter_id,
            value,
        )

        before_id = self._latest_observation_id

        request_id = self._logger.record_event(
            attempt_id=attempt_id,
            phase=ExperimentPhase.ISOLATION,
            event_type="PARAMETER_ADJUSTMENT",
            status=EventStatus.REQUESTED,
            before_observation_id=before_id,
            parameters=(
                ParameterEntry(
                    parameter_id=parameter_id,
                    value=value,
                    source=ParameterSource.REQUESTED,
                ),
            ),
        )

        try:

            setter(value)

        except Exception as error:

            self._latest_observation_id = None
            self._state = ExperimentState.FAULT

            self._logger.record_event(
                attempt_id=attempt_id,
                phase=ExperimentPhase.ISOLATION,
                event_type="ACTION_RESULT",
                status=EventStatus.FAILED,
                parent_event_id=request_id,
                details={
                    "parameter_id": parameter_id,
                    "error": str(error),
                },
            )

            raise

        # A setter returning normally does not
        # automatically establish a reported value.
        parameters = ()
        status = EventStatus.UNVERIFIED

        details = {
            "parameter_id": parameter_id,
            "simulated": True,
        }

        try:

            reported = getter()

            if reported is not None:

                reported = self._registry.validate_value(
                    parameter_id,
                    reported,
                )

                parameters = (
                    ParameterEntry(
                        parameter_id=parameter_id,
                        value=reported,
                        source=ParameterSource.SIMULATED,
                    ),
                )

                status = EventStatus.REPORTED_COMPLETED

        except Exception as error:

            details["readback_error"] = str(error)

        try:

            self._logger.record_event(
                attempt_id=attempt_id,
                phase=ExperimentPhase.ISOLATION,
                event_type="ACTION_RESULT",
                status=status,
                parent_event_id=request_id,
                parameters=parameters,
                details=details,
            )

        except Exception:

            self._latest_observation_id = None
            self._state = ExperimentState.FAULT

            raise

        self._pending_action_id = request_id
        self._latest_observation_id = None

        # Endcap changes may invalidate a selected ROI.
        # The full original frame is still retained.
        if parameter_id.startswith("endcap_"):

            self._preprocessing_config = replace(
                self._preprocessing_config,
                roi=None,
            )

        return request_id

    def _save_observation(
        self,
        attempt_id: str,
        capture: CameraCapture,
        phase: ExperimentPhase,
        parent_event_id: str | None = None,
        notes: str | None = None,
    ) -> str:
        """
        Analyse and persist the same original capture.

        Analysis errors do not discard raw images.
        """

        preprocessing_config = deepcopy(
            self._preprocessing_config
        )

        feature_config = deepcopy(
            self._feature_config
        )

        analysis_config = {
            "preprocessing": asdict(
                preprocessing_config
            ),
            "feature_extraction": asdict(
                feature_config
            ),
        }

        features = None
        analysis_error = None

        try:

            vision = VisionService(
                preprocessor=ImagePreprocessor(
                    preprocessing_config
                ),
                feature_extractor=ImageFeatureExtractor(
                    feature_config
                ),
            )

            features = vision.analyze(capture)

        except Exception as error:

            analysis_error = str(error) or type(error).__name__

        # An invalid ROI may itself have caused analysis
        # to fail. Preserve the requested configuration,
        # but do not store an invalid effective ROI.
        effective_roi = (
            preprocessing_config.roi
            if features is not None
            else None
        )

        return self._logger.record_observation(
            attempt_id=attempt_id,
            phase=phase,
            capture=capture,
            features=features,
            roi=effective_roi,
            analysis_config=analysis_config,
            parent_event_id=parent_event_id,
            analysis_error=analysis_error,
            notes=notes,
        )
