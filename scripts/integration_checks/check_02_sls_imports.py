
from src.hardware import slsClockLibrary_DSTG_v4 as slscl


REQUIRED = {
    "SLSPatGen": (
        "prepLoadSequence",
        "write_idle_parameters",
        "write_pulse_parameters",
        "sendStartPatternCmd",
    ),
    "Pulse_Channel": (),
    "Idle_Channel": (),
}


def main():
    print("=== SLS library check ===")

    for class_name, methods in REQUIRED.items():
        cls = getattr(slscl, class_name, None)

        if cls is None:
            raise RuntimeError(
                f"Missing class: {class_name}"
            )

        print(f"{class_name}: OK")

        for method in methods:
            if not callable(getattr(cls, method, None)):
                raise RuntimeError(
                    f"Missing method: {class_name}.{method}"
                )

            print(f"  {method}: OK")

    print("\nSLS API check passed.")


if __name__ == "__main__":
    main()
