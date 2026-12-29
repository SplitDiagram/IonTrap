from .trap_controller import TrapController


class SimulatedTrapController(TrapController):
    """
    Simple software-only implementation of trap controls.

    Stores simulated settings and prints adjustments.
    No physical equipment is accessed.
    """

    def __init__(self) -> None:

        self._trap_drive = None
        self._fdt_amplitude = None
        self._ndt_amplitude = None

        self._endcaps = {
            1: None,
            2: None,
        }

    # --------------------------------------------------
    # Trap drive
    # --------------------------------------------------

    def set_trap_drive(self, amplitude: float) -> None:

        self._trap_drive = amplitude

        print(f"[SIMULATED] Trap drive set to {amplitude}")

    def get_trap_drive(self) -> float | None:

        return self._trap_drive

    # --------------------------------------------------
    # Far-detuned amplitude
    # --------------------------------------------------

    def set_fdt_amplitude(self, amplitude: float) -> None:

        self._fdt_amplitude = amplitude

        print(f"[SIMULATED] FDT amplitude set to {amplitude}")

    def get_fdt_amplitude(self) -> float | None:

        return self._fdt_amplitude

    # --------------------------------------------------
    # Near-detuned amplitude
    # --------------------------------------------------

    def set_ndt_amplitude(self, amplitude: float) -> None:

        self._ndt_amplitude = amplitude

        print(f"[SIMULATED] NDT amplitude set to {amplitude}")

    def get_ndt_amplitude(self) -> float | None:

        return self._ndt_amplitude

    # --------------------------------------------------
    # Endcap electrodes
    # --------------------------------------------------

    def set_endcap(
        self,
        electrode: int,
        voltage: float,
    ) -> None:

        if type(electrode) is not int or electrode not in (1, 2):
            raise ValueError("Endcap must be 1 or 2")

        self._endcaps[electrode] = voltage

        print(
            f"[SIMULATED] Endcap {electrode} "
            f"set to {voltage} V"
        )

    def get_endcap(self, electrode: int) -> float | None:

        if type(electrode) is not int or electrode not in (1, 2):
            raise ValueError("Endcap must be 1 or 2")

        return self._endcaps[electrode]