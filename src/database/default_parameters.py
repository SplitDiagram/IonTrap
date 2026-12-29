
"""
Initial experimental parameter definitions.

These definitions describe the data we intend to collect.
They do not configure or control laboratory equipment.

Unconfirmed units are deliberately left unspecified.
"""

from .parameter_definition import (
    ParameterDefinition,
    ParameterDataType,
    ParameterRole,
)


DEFAULT_PARAMETERS = (

    # --------------------------------------------------
    # Pre-ablation configuration
    # --------------------------------------------------

    ParameterDefinition(
        parameter_id="ablation_pulses",
        display_name="Ablation Pulse Count",
        data_type=ParameterDataType.INTEGER,
        role=ParameterRole.CONFIGURATION,
        unit="pulses",
        description=(
            "Number of pulses configured for an "
            "ablation sequence."
        ),
    ),

    ParameterDefinition(
        parameter_id="waveplate_angle",
        display_name="Waveplate Angle",
        data_type=ParameterDataType.FLOAT,
        role=ParameterRole.CONTROL,
        unit=None,
        description=(
            "Waveplate position associated with laser power. "
            "Initially recorded manually from the ELLO system. "
            "Device units require confirmation."
        ),
    ),

    # --------------------------------------------------
    # Ablation measurements
    # --------------------------------------------------

    ParameterDefinition(
        parameter_id="ablation_current",
        display_name="Ablation Current",
        data_type=ParameterDataType.FLOAT,
        role=ParameterRole.MEASUREMENT,
        unit="nA",
        description=(
            "Current observed during the ablation event. "
            "Measurement method and timing are recorded separately."
        ),
    ),

    # --------------------------------------------------
    # Ion isolation controls
    # --------------------------------------------------

    ParameterDefinition(
        parameter_id="trap_drive_amp",
        display_name="Trap Drive Amplitude",
        data_type=ParameterDataType.FLOAT,
        role=ParameterRole.CONTROL,
        unit=None,
        description=(
            "Trap drive amplitude setting. "
            "Device units require confirmation."
        ),
    ),

    ParameterDefinition(
        parameter_id="fdt_amplitude",
        display_name="Far-Detuned Amplitude",
        data_type=ParameterDataType.FLOAT,
        role=ParameterRole.CONTROL,
        unit=None,
        description=(
            "Amplitude setting associated with the "
            "far-detuned laser."
        ),
    ),

    ParameterDefinition(
        parameter_id="ndt_amplitude",
        display_name="Near-Detuned Amplitude",
        data_type=ParameterDataType.FLOAT,
        role=ParameterRole.CONTROL,
        unit=None,
        description=(
            "Amplitude setting associated with the "
            "near-detuned laser."
        ),
    ),

    ParameterDefinition(
        parameter_id="endcap_1",
        display_name="Endcap 1 Voltage",
        data_type=ParameterDataType.FLOAT,
        role=ParameterRole.CONTROL,
        unit="V",
        description=(
            "Voltage setting associated with the "
            "first endcap electrode."
        ),
    ),

    ParameterDefinition(
        parameter_id="endcap_2",
        display_name="Endcap 2 Voltage",
        data_type=ParameterDataType.FLOAT,
        role=ParameterRole.CONTROL,
        unit="V",
        description=(
            "Voltage setting associated with the "
            "second endcap electrode."
        ),
    ),
)
