"""Set and read five fictional values using only the simulated controller."""

from src.hardware.simulated_trap_controller import SimulatedTrapController


def main():
    controller = SimulatedTrapController()
    controller.set_trap_drive(1.0)
    controller.set_fdt_amplitude(2.0)
    controller.set_ndt_amplitude(3.0)
    controller.set_endcap(1, 4.0)
    controller.set_endcap(2, 5.0)

    print("\n[SIMULATED] Stored settings")
    print("trap_drive_amp =", controller.get_trap_drive())
    print("fdt_amplitude =", controller.get_fdt_amplitude())
    print("ndt_amplitude =", controller.get_ndt_amplitude())
    print("endcap_1 =", controller.get_endcap(1), "V")
    print("endcap_2 =", controller.get_endcap(2), "V")


if __name__ == "__main__":
    main()
