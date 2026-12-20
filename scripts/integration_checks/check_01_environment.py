
import importlib.util
import platform
import sys


PACKAGES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "serial": "pyserial",
    "PIL": "Pillow",
    "skimage": "scikit-image",
    "pytest": "pytest",
}


def main():
    print("=== Python environment ===")
    print("Python:", sys.version)
    print("Executable:", sys.executable)
    print("Operating system:", platform.platform())

    print("\n=== Dependencies ===")

    for module, package in PACKAGES.items():
        found = importlib.util.find_spec(module) is not None

        print(
            f"{package:15} "
            f"{'OK' if found else 'MISSING'}"
        )


if __name__ == "__main__":
    main()
