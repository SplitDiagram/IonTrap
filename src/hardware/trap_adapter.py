
from abc import ABC, abstractmethod


class TrapAdapter(ABC):
    """
    Abstract interface for ion-trap hardware operations.

    Defines the operations required by the experiment
    controller without depending on the SLS library.

    Implementations:
        - SimulatedTrapAdapter
        - SLSTrapAdapter

    Hardware execution must be explicitly authorised.
    """

    @abstractmethod
    def connect(self) -> None:
        """
        Establish a connection to the trap control system.

        SLS equivalent:
            Create SLSPatGen and select the serial port.
        """
        pass

    @abstractmethod
    def configure_channels(self) -> None:
        """
        Configure the required pulse channels.

        SLS equivalent:
            Create Pulse_Channel objects and assign
            the pulse_channel_list.
        """
        pass

    @abstractmethod
    def apply_idle_settings(self) -> None:
        """
        Apply the validated idle/standby configuration.

        SLS equivalent:
            Create Idle_Channel objects and call
            write_idle_parameters().

        This operation may change physical hardware state.
        """
        pass

    @abstractmethod
    def prepare_ablation(self, config) -> None:
        """
        Prepare an ablation sequence using approved settings.

        Args:
            config:
                Configuration containing the permitted
                ablation parameters.

        Preparation must not initiate ablation.
        """
        pass

    @abstractmethod
    def execute_ablation(self, approval) -> None:
        """
        Execute a previously prepared ablation sequence.

        Args:
            approval:
                An explicit authorisation object or token
                verified by the implementing adapter.

        Requires valid preparation, operator approval
        and hardware safety checks.
        """
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """
        Close hardware communication resources.

        Must not silently trigger an ablation sequence.
        """
        pass
