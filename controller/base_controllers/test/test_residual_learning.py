"""The model residual's learning through ``MPC_Controller``, with time-stamped sensors as on the car; the plant is the MPC's
own model with a stronger drive."""
import logging

import numpy as np
import pytest

progress_mpc = pytest.importorskip("progress_mpc")
pytest.importorskip("progress_mpc.residual")

from controller.mpc.mpc_controller import MPC_Controller  # noqa: E402

LAG = 0.0075  # from the start of a cycle to its command acting


def drive(mode, steps=240, pause_at=None):
    """Closed loop on a circle; readings every 10 ms, linear over each period."""
    clock = {'t': 0.0}
    controller = MPC_Controller('ccw', logging.getLogger('test'), clock=lambda: clock['t'])
    mpc = controller.mpc
    if mode != 'off':
        controller.configure_residual_learning(drive=mode == 'drive')
    a = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    # an ellipse: the speed has to change for the drive to be seen
    controller.set_centerline(np.c_[9 * np.cos(a), 3 * np.sin(a)], np.full(300, 1.0), np.full(300, 1.0))
    values = {**mpc.parameters, 'residual_vx_drive': 1.5}
    plant = np.array([values[name] for name in mpc.parameter_names])
    z = np.r_[9.0, 0.0, np.pi / 2, 1.0, 0.0, 0.0, 0.0, np.zeros(mpc.history_length)]
    readings, max_error = [(LAG - 0.05, 1.0, 0.0), (LAG, 1.0, 0.0)], []
    for k in range(steps):
        now = clock['t']
        while controller.residual is not None and readings and readings[0][0] <= now:
            t, vx, yaw_rate = readings.pop(0)
            controller.residual.measured_speed(t, vx)
            controller.residual.measured_yaw_rate(t, yaw_rate)
        if k == pause_at:
            controller.reset()
        if controller.last_cmd is not None:
            controller.report_applied(*controller.last_cmd)
        controller.learn_residual(now + LAG, z[4])
        speed, steer = controller.main_loop(*z[:6])
        following = np.asarray(mpc.model_step(z, steer, speed, plant))
        for i in range(1, 6):
            readings.append((now + LAG + 0.01 * i, *(z[[3, 5]] + (following[[3, 5]] - z[[3, 5]]) * i / 5)))
        z = following
        clock['t'] = now + mpc.control_dt
    return controller


def test_off_changes_nothing():
    controller = drive('off', steps=30)
    assert controller.residual is None
    assert not any(key.startswith('residual') for key in controller.diagnostics())


def test_shadow_learns_but_does_not_drive_with_it():
    controller = drive('shadow')
    diagnostics = controller.diagnostics()
    assert diagnostics['residual_vx_updates'] > 200
    assert diagnostics['residual_vx_error_ratio'] < 0.5
    assert controller.mpc.parameters['residual_vx_drive'] == 0.0


def test_drive_plans_with_the_learned_model():
    controller = drive('drive')
    assert controller.failures == 0
    assert controller.mpc.parameters['residual_vx_drive'] > 0.5
    assert controller.mpc.parameters['residual_vx_drive'] == controller.residual.learner.weights[0, 3]


def test_a_reset_keeps_what_was_learned():
    controller = drive('drive', steps=150, pause_at=100)
    assert controller.resets == 1
    assert controller.diagnostics()['residual_vx_updates'] > 130
