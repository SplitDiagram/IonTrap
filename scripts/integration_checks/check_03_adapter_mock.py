
from unittest.mock import MagicMock, patch

from src.hardware.sls_trap_adapter import SLSTrapAdapter
from src.hardware import slsClockLibrary_DSTG_v4 as slscl


def main():
    fake_sls = MagicMock()

    with patch.object(slscl, "SLSPatGen", return_value=fake_sls):
        trap = SLSTrapAdapter()

        trap.connect()
        fake_sls_instance = trap.pattern_generator
        assert fake_sls_instance is fake_sls
        print("1. Connection wrapper: PASS")

        trap.configure_channels()
        assert len(fake_sls.pulse_channel_list) == 18
        print("2. Pulse channels: PASS")

        trap.apply_idle_settings()
        fake_sls.write_idle_parameters.assert_called_once()
        print("3. Idle settings: PASS")

        # Only construct the sequence; never start it.
        trap.prepare_ablation(None)
        fake_sls.prepLoadSequence.assert_called_once()
        print("4. Ablation preparation: PASS")

        fake_sls.sendStartPatternCmd.assert_not_called()
        print("5. No sequence started: PASS")

    print("\nAdapter mock check passed.")


if __name__ == "__main__":
    main()
