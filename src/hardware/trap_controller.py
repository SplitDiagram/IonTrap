from abc import ABC, abstractmethod


class TrapController(ABC):
    """
    Abstract interface for controlling experimental
    ion-trap parameters.

    Implementations may use simulated values or
    physical laboratory instruments.
    """

    @abstractmethod
    def set_trap_drive(self, amplitude: float) -> None:
        pass

    @abstractmethod
    def get_trap_drive(self) -> float | None:
        pass

    @abstractmethod
    def set_fdt_amplitude(self, amplitude: float) -> None:
        pass

    @abstractmethod
    def get_fdt_amplitude(self) -> float | None:
        pass

    @abstractmethod
    def set_ndt_amplitude(self, amplitude: float) -> None:
        pass

    @abstractmethod
    def get_ndt_amplitude(self) -> float | None:
        pass

    @abstractmethod
    def set_endcap(self, electrode: int, voltage: float) -> None:
        pass

    @abstractmethod
    def get_endcap(self, electrode: int) -> float | None:
        pass