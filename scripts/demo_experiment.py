
from src.hardware.simulated_trap import (
    SimulatedTrapAdapter,
    AblationConfig,
    SimulationApproval,
)
from src.hardware.simulated_camera import (
    SimulatedCameraAdapter,
)
from src.automation.experiment_controller import (
    ExperimentController,
)


trap = SimulatedTrapAdapter()

camera = SimulatedCameraAdapter(
    "data/raw/camera_simulation",
    loop=True,
)

controller = ExperimentController(trap, camera)

# 1. Connect.
controller.connect_trap()
controller.connect_camera()

# 2. Follow the original SLS setup.
controller.configure_channels()
controller.apply_idle_settings()

# 3. Prepare a simulated loading sequence.
controller.prepare_ablation(
    AblationConfig(pulse_count=30)
)

print("State:", controller.state.value)

# 4. Explicitly approve simulated execution.
controller.execute_ablation(
    SimulationApproval(
        operator="test_operator",
        approved=True,
    )
)

# 5. Capture an image.
capture = controller.capture_image()

print("Captured:", capture.source_id)
print("Shape:", capture.pixels.shape)

# 6. Inspect experiment history.
print("\nEXPERIMENT HISTORY")

for event in controller.events:
    print(
        event.timestamp.isoformat(),
        event.action,
        "SUCCESS" if event.success else "FAILED",
        event.details,
    )

# 7. Disconnect.
controller.disconnect_camera()
controller.disconnect_trap()
