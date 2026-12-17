
from copy import deepcopy
from dataclasses import replace
from typing import Any, Callable

from src.hardware.trap_adapter import TrapAdapter
from src.hardware.camera_adapter import (
    CameraAdapter,
    CameraCapture,
)

from .experiment_state import (
    ExperimentState,
    ExperimentEvent,
)


class ExperimentController:
    """
    Coordinates the ion-trap experiment workflow.

    Responsibilities:
        - Enforce the setup sequence.
        - Delegate operations to the hardware adapters.
        - Acquire camera images.
        - Record experiment events.
        - Report failures.

    Does not perform low-level hardware control,
    image processing or autonomous decision-making.
    """

    def __init__(
        self,
        trap: TrapAdapter,
        camera: CameraAdapter,
    ) -> None:

        if not isinstance(trap, TrapAdapter):
            raise TypeError("trap must implement TrapAdapter")

        if not isinstance(camera, CameraAdapter):
            raise TypeError("camera must implement CameraAdapter")

        self._trap = trap
        self._camera = camera

        self._state = ExperimentState.DISCONNECTED
        self._camera_connected = False
        self._events: list[ExperimentEvent] = []

    @property
    def state(self) -> ExperimentState:
        return self._state

    @property
    def camera_connected(self) -> bool:
        return self._camera_connected

    @property
    def events(self) -> tuple[ExperimentEvent, ...]:
        """Return independent copies of recorded events."""
        return tuple(
            replace(event, details=deepcopy(event.details))
            for event in self._events
        )

    def _record(
        self,
        action: str,
        success: bool,
        **details: Any,
    ) -> None:
        self._events.append(
            ExperimentEvent(
                action=action,
                success=success,
                details=deepcopy(details),
            )
        )

    def _require_state(
        self,
        expected: ExperimentState,
    ) -> None:
        if self._state != expected:
            raise RuntimeError(
                f"Expected '{expected.value}', "
                f"but experiment is '{self._state.value}'"
            )

    def _run_trap_step(
        self,
        action: str,
        expected: ExperimentState,
        next_state: ExperimentState,
        operation: Callable[[], None],
        **details: Any,
    ) -> None:
        """
        Run one validated workflow step.

        The controller advances only after the adapter
        reports successful completion.
        """
        self._require_state(expected)

        try:
            operation()
        except Exception as error:
            self._state = ExperimentState.FAULT

            self._record(
                action,
                False,
                error=str(error),
                **details,
            )
            raise

        self._state = next_state

        self._record(
            action,
            True,
            **details,
        )

    # --------------------------------------------------
    # SLS setup workflow
    # --------------------------------------------------

    def connect_trap(self) -> None:
        """Establish the trap control connection."""
        self._run_trap_step(
            "connect_trap",
            ExperimentState.DISCONNECTED,
            ExperimentState.CONNECTED,
            self._trap.connect,
        )

    def configure_channels(self) -> None:
        """Configure the existing SLS pulse channels."""
        self._run_trap_step(
            "configure_channels",
            ExperimentState.CONNECTED,
            ExperimentState.CHANNELS_CONFIGURED,
            self._trap.configure_channels,
        )

    def apply_idle_settings(self) -> None:
        """Apply the validated SLS idle configuration."""
        self._run_trap_step(
            "apply_idle_settings",
            ExperimentState.CHANNELS_CONFIGURED,
            ExperimentState.IDLE_READY,
            self._trap.apply_idle_settings,
        )

    def prepare_ablation(self, config: Any) -> None:
        """
        Prepare the ablation sequence without starting it.

        The concrete adapter validates config.
        """
        self._run_trap_step(
            "prepare_ablation",
            ExperimentState.IDLE_READY,
            ExperimentState.ABLATION_PREPARED,
            lambda: self._trap.prepare_ablation(config),
            pulse_count=getattr(config, "pulse_count", None),
        )

    def execute_ablation(self, approval: Any) -> None:
        """
        Execute a prepared sequence only after approval.

        The adapter must independently verify approval
        and applicable hardware safety requirements.
        """
        self._require_state(
            ExperimentState.ABLATION_PREPARED
        )

        if (
            getattr(approval, "approved", None) is not True
            or not isinstance(
                getattr(approval, "operator", None), str
            )
            or not approval.operator.strip()
        ):
            self._record(
                "execute_ablation",
                False,
                reason="approval_not_granted",
            )
            raise PermissionError(
                "Valid operator approval is required"
            )

        self._run_trap_step(
            "execute_ablation",
            ExperimentState.ABLATION_PREPARED,
            ExperimentState.IDLE_READY,
            lambda: self._trap.execute_ablation(approval),
            operator=approval.operator,
        )

    def disconnect_trap(self) -> None:
        """
        Disconnect and clear the controller's trap state.

        Can also be used after an adapter fault.
        """
        if self._state == ExperimentState.DISCONNECTED:
            raise RuntimeError("Trap is already disconnected")

        try:
            self._trap.disconnect()
        except Exception as error:
            self._state = ExperimentState.FAULT

            self._record(
                "disconnect_trap",
                False,
                error=str(error),
            )
            raise

        self._state = ExperimentState.DISCONNECTED
        self._record("disconnect_trap", True)

    # --------------------------------------------------
    # Camera operations
    # --------------------------------------------------

    def connect_camera(self) -> None:
        """Connect the camera independently of the trap."""
        if self._camera_connected:
            raise RuntimeError("Camera is already connected")

        try:
            self._camera.connect()
        except Exception as error:
            self._record(
                "connect_camera",
                False,
                error=str(error),
            )
            raise

        self._camera_connected = True
        self._record("connect_camera", True)

    def capture_image(self) -> CameraCapture:
        """Acquire an image and record its metadata."""
        if not self._camera_connected:
            raise RuntimeError("Camera is not connected")

        try:
            capture = self._camera.capture_image()
        except Exception as error:
            self._record(
                "capture_image",
                False,
                error=str(error),
            )
            raise

        self._record(
            "capture_image",
            True,
            source_id=capture.source_id,
            image_shape=tuple(capture.pixels.shape),
            captured_at=capture.captured_at.isoformat(),
        )

        return capture

    def disconnect_camera(self) -> None:
        """Release camera acquisition resources."""
        if not self._camera_connected:
            raise RuntimeError("Camera is already disconnected")

        try:
            self._camera.disconnect()
        except Exception as error:
            self._record(
                "disconnect_camera",
                False,
                error=str(error),
            )
            raise

        self._camera_connected = False
        self._record("disconnect_camera", True)
