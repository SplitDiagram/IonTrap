
from serial.tools import list_ports


def main():
    print("=== Available serial ports ===")

    ports = list(list_ports.comports())

    if not ports:
        print("No serial devices discovered.")
        return

    for port in ports:
        print(f"Device: {port.device}")
        print(f"Description: {port.description}")
        print(f"Serial number: {port.serial_number}")
        print("---")

    print("Discovery completed; no port was opened.")


if __name__ == "__main__":
    main()
