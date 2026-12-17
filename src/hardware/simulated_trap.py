
from dataclasses import dataclass
from enum import Enum

from .trap_adapter import TrapAdapter


class TrapState(str, Enum):
    """Current simulated SLS workflow state."""

    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    CHANNELS_CONFIGURED = "channels_configured"
    IDLE_READY = "idle_ready"
    ABLATION_PREPARED = "ablation_prepared"


@dataclass(frozen=True)
class AblationConfig:
    """User-adjustable settings for simulated loading."""

    pulse_count: int = 30

    def __post_init__(self) -> None:
        if type(self.pulse_count) is not int:
            raise TypeError("pulse_count must be an integer")

        # Development-only validation based on the
        # increment/max comments in the example notebook.
        # NOT certified laboratory operating limits.
        if not 5 <= self.pulse_count <= 70:
            raise ValueError(
                "Simulated pulse_count must be between 5 and 70"
            )

        if self.pulse_count % 5 != 0:
            raise ValueError(
                "Simulated pulse_count must increase in steps of 5"
            )


@dataclass(frozen=True)
class SimulationApproval:
    """Explicit approval record used only in simulation."""

    operator: str
    approved: bool

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError("operator must be a string")

        if not self.operator.strip():
            raise ValueError("operator cannot be empty")

        if type(self.approved) is not bool:
            raise TypeError("approved must be a boolean")


class SimulatedTrapAdapter(TrapAdapter):
    """
    Simulates the initial SLS setup and ablation workflow.

    No serial communication, SLS imports, delays,
    hardware commands or physical trap behaviour.

    Each step validates the preceding workflow state.
    """

    PULSE_CHANNELS = (
        "DDS1Freq",
        "DDS1Amp",
        "DDS2Freq",
        "DDS2Amp",
        "DDS3Freq",
        "DDS3Amp",
        "DDS4Freq",
        "DDS4Amp",
        "DAC1A",
        "DAC1B",
        "DAC1C",
        "DAC1D",
        "DIO1",
        "DIO2",
        "Counter1Gate",
        "Counter2Gate",
        "Counter3Gate",
        "TriggeredSampler",
    )

    def __init__(self) -> None:
        self._state = TrapState.DISCONNECTED
        self._channels: tuple[str, ...] = ()
        self._ablation_config: AblationConfig | None = None
        self._events: list[dict] = []

    @property
    def state(self) -> TrapState:
        return self._state

    @property
    def channels(self) -> tuple[str, ...]:
        return self._channels

    @property
    def prepared_ablation(self) -> AblationConfig | None:
        return self._ablation_config

    @property
    def events(self) -> list[dict]:
        """Return copies so callers cannot edit history."""
        return [event.copy() for event in self._events]

    def _require_state(self, expected: TrapState) -> None:
        if self._state != expected:
            raise RuntimeError(
                f"Expected state '{expected.value}', "
                f"but current state is '{self._state.value}'"
            )

    def _record(self, action: str, **details) -> None:
        self._events.append({
            "action": action,
            **details,
        })

    def connect(self) -> None:
        """
        Simulate connecting to the pattern generator.

        Notebook equivalent:
            SLSPatGen = slscl.SLSPatGen(...)
        """
        self._require_state(TrapState.DISCONNECTED)

        self._state = TrapState.CONNECTED
        self._record("connect")

    def configure_channels(self) -> None:
        """
        Simulate creating and assigning Pulse_Channel objects.

        No actual SLS objects are created.
        """
        self._require_state(TrapState.CONNECTED)

        self._channels = self.PULSE_CHANNELS
        self._state = TrapState.CHANNELS_CONFIGURED

        self._record(
            "configure_channels",
            channel_count=len(self._channels),
        )

    def apply_idle_settings(self) -> None:
        """
        Simulate applying the laboratory standby settings.

        Notebook equivalent:
            Define Idle_Channel objects and call
            write_idle_parameters().

        We do NOT duplicate or transmit device values.
        """
        self._require_state(TrapState.CHANNELS_CONFIGURED)

        self._state = TrapState.IDLE_READY
        self._record("apply_idle_settings")

    def prepare_ablation(self, config: AblationConfig) -> None:
        """
        Simulate preparing the SLS load sequence.

        Notebook equivalent:
            prepLoadSequence(...)
            write_pulse_parameters()

        Actual pulse parameters are not generated.
        """
        self._require_state(TrapState.IDLE_READY)

        if not isinstance(config, AblationConfig):
            raise TypeError(
                "config must be an AblationConfig"
            )

        self._ablation_config = config
        self._state = TrapState.ABLATION_PREPARED

        self._record(
            "prepare_ablation",
            pulse_count=config.pulse_count,
        )

    def execute_ablation(
        self,
        approval: SimulationApproval,
    ) -> None:
        """
        Record an approved simulated ablation.

        Notebook equivalent:
            sendStartPatternCmd(1)

        No hardware or physical ions are affected.
        """
        self._require_state(TrapState.ABLATION_PREPARED)

        if not isinstance(approval, SimulationApproval):
            raise TypeError(
                "approval must be SimulationApproval"
            )

        if not approval.approved:
            raise PermissionError(
                "Simulated ablation was not approved"
            )

        assert self._ablation_config is not None

        self._record(
            "execute_ablation",
            pulse_count=self._ablation_config.pulse_count,
            operator=approval.operator,
            simulated=True,
        )

        # A new ablation must be prepared before reuse.
        self._ablation_config = None
        self._state = TrapState.IDLE_READY

    def disconnect(self) -> None:
        """Simulate closing the SLS connection."""
        if self._state == TrapState.DISCONNECTED:
            raise RuntimeError(
                "Trap is already disconnected"
            )

        self._record("disconnect")

        self._channels = ()
        self._ablation_config = None
        self._state = TrapState.DISCONNECTED
