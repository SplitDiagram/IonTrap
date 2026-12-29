from .trap_adapter import TrapAdapter
from . import slsClockLibrary_DSTG_v4 as slscl
import time

class SLSTrapAdapter(TrapAdapter):

    def __init__(self):
        self.pattern_generator = None
        self.channels_configured = False
        self.idle_settings_applied = False
        self.ablation_prepared = False

    def connect(self):
        self.pattern_generator = slscl.SLSPatGen(115200, 0.05)

    def configure_channels(self) -> None:

        if self.pattern_generator is None:
            raise RuntimeError("Pattern generator not connected")

        FD_Freq = slscl.Pulse_Channel("DDS1Freq")
        FD_Amp = slscl.Pulse_Channel("DDS1Amp")
        ND_Freq = slscl.Pulse_Channel("DDS2Freq")
        ND_Amp = slscl.Pulse_Channel("DDS2Amp")
        CLK_Freq = slscl.Pulse_Channel("DDS3Freq")
        CLK_Amp = slscl.Pulse_Channel("DDS3Amp")
        DDS4_Freq = slscl.Pulse_Channel("DDS4Freq")
        DDS4_Amp = slscl.Pulse_Channel("DDS4Amp")
        RP = slscl.Pulse_Channel("DAC1A")
        CO = slscl.Pulse_Channel("DAC1B")
        DAC1C = slscl.Pulse_Channel("DAC1C")
        DAC1D = slscl.Pulse_Channel("DAC1D")
        DI01 = slscl.Pulse_Channel("DI01")
        DIO2 = slscl.Pulse_Channel("DIO2")
        CTG1 = slscl.Pulse_Channel("Counter1Gate")
        CTG2 = slscl.Pulse_Channel("Counter2Gate")
        CTG3 = slscl.Pulse_Channel("Counter3Gate")
        TGSMP = slscl.Pulse_Channel("TriggeredSampler")
        Pulse_Channel_List = [FD_Freq, FD_Amp,ND_Freq,ND_Amp, CLK_Freq, CLK_Amp, DDS4_Freq, DDS4_Amp, RP, CO, DAC1C, DAC1D, DIO1, DIO2, CTG1, CTG2, CTG3, TGSMP ]
        PatternDuration = 0.0

        self.pattern_generator.pulse_channel_list = Pulse_Channel_List

        self.channels_configured = True

        print("Channels configured")

    def apply_idle_settings(self)->None:
        if self.pattern_generator is None:
            raise RuntimeError("Pattern generator not connected")

        FD_Idle_Freq = slscl.Idle_Channel("DDS1IdleFreq", 220E6)
        FD_Idle_Amp = slscl.Idle_Channel("DD51IdleAmp", 65)
        ND_Idle_Freq = slscl.Idle_Channel("DDS2IdleFreq",422E6)
        ND_Idle_Amp = slscl.Idle_Channel("DDS2IdleAmp", 55)
        CLK_Idle_Freq = slscl.Idle_Channel("DDS3IdleFreq", 88E6)
        CLK_Idle_Amp = slscl.Idle_Channel("DDS3IdleAmp",0)
        DDS4_Idle_Freq = slscl.Idle_Channel("DDS4IdleFreq",100E6)
        DDS4_Idle_Amp = slscl.Idle_Channel("DDS4IdleAmp", 0)
        rp_amp=0.85
        RP_Idle = slscl.Idle_Channel("DAC1AIdleValue", rp_amp)
        co_amp=1.3
        co_amp_off=0.0
        CO_Idle = slscl.Idle_Channel("DAC1BIdleValue", co_amp_off)
        fd_mems_amp_on=2.3;fd_mems_amp_off=5.e
        FD_MEMS_Idle = slscl.Idle_Channel("DAC1CIdleValue", fd_mems_amp_on)
        fand_mems_amp_on=1.4; fdnd_mems_amp_off=5.0
        FDND_MEMS_Idle = slscl.Idle_Channel("DAC1DIdleValue", fdnd_mems_amp_on)
        DI01_Idle = slscl.Idle_Channel("DI01IdleValue", 0)
        DI02_Idle = slscl.Idle_Channel("DI02IdleValue",0)
        TriggeredSampler_Idle = slscl.Idle_Channel("TriggeredSamplerIdleValue",0)
        Idle_Channel_List = [FD_Idle_Freq, FD_Idle_Amp,ND_Idle_Freq,ND_Idle_Amp,CLK_Idle_Freq,CLK_Idle_Amp,DDS4_Idle_Freq,DDS4_Idle_Amp,RP_Idle,CO_Idle,FDND_MEMS_Idle,DI01_Idle,DI02_Idle, TriggeredSampler_Idle]
        self.pattern_generator.idle_channel_list = Idle_Channel_List
        self.pattern_generator.write_idle_parameters()
        time.sleep(0.5)
        self.pattern_generator.readSerialNoPrint()
        self.idle_settings_applied = True
        print("idle settings applied")

    def prepare_ablation(self, config) ->None:
        if self.pattern_generator is None:
            raise RuntimeError("Pattern generator not connected")
        fd_freq = 220e6
        fd_amp = 6
        nd_freq = 422e6
        nd_amp = 100
        гр_атр = 0.85
        fd_mems_amp_on=2.5
        fdnd_mems_amp_on=1.4
        ablation delay=3e-3
        N_ablation_pulses= 30 #number of pulses can be increased by increments of 5 up to 70
        ablation_pulse_rate=1e3
        pattern_dur=ablation_delay + N_ablation_pulses / ablation_pulse_rate + 1e-6 + 5e-3

        self.pattern_generator.prepLoadSequence(fd_freq, fd_amp, nd_freq, nd_amp, rp_amp, fo_mems_amp_on, fand_mems_amp_on, ablation_delay,N_ablation_pulses, ablation_pulse_rate, pattern_dur)

        self.ablation_prepared = True

        print("ablation prepared")


    def execute_ablation(self, approval) ->None:
        if self.pattern_generator is None:
            raise RuntimeError("Pattern generator not connected")

        if not self.ablation_prepared:
            raise RuntimeError("Ablation not prepared yet")

        self.pattern_generator.serial.reset_input_buffer()
        self.pattern_generator.readSerial()
        self.pattern_generator.sendStartPatternCmd(1)

        print("ablation executed, check camera")


    def disconnect(self):
        return super().disconnect()