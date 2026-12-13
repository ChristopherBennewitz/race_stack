"""Temporal-difference learning of AC4MPC's critic on the car: recording, and optionally learning online.

`CriticLearning` is the car's side of ``progress_mpc.critic_td`` (see its docstring for what is learned and the guards).
`MPC_Controller` calls `after_plan` once per control cycle, right after the planner stepped, and `interrupted` when the
planner did not drive the car (the recovery maneuver, a reset, a jump of the state estimate). From the planner's
observation (`Ac4Mpc.observation`, the one its actor and critic read) and the car's own measurements it builds the
stream the learner takes:

- the reward of the previous command is the PPO env's: progress along the centerline, wall proximity, a crash penalty
  and the smoothness of the commands, with the weights the policy was trained with (stored in the exported policy);
- the car cannot crash, so a 'crash' is the collision circle (the CoG clearance less the track margin) touching the wall
  in the width-based track model: the same definition as the sim's, up to the walls being the track's half-widths;
- recording writes the stream to ``record_dir`` (``progress_mpc.critic_td.StreamRecorder``) for offline fine-tuning
  (``progress_mpc/scripts/finetune_critic.py``); learning online additionally trains on a background thread and loads
  the new critic into the planner between two control cycles, never during one.

Modes: ``record`` (log only), ``online`` (learn, log nothing) or ``both``. Nothing here changes the actor or the OCP.
"""

import time
from pathlib import Path

import numpy as np

MODES = ('record', 'online', 'both')
SAVE_SECONDS = 60.0  # how often an online-learned critic is written to disk


class CriticLearning:
    """Feeds ``progress_mpc.critic_td`` from the car's control cycles; see the module docstring."""

    def __init__(self, planner, policy, wall_distance, mode='record', record_dir='ac4mpc_learning', radius=None,
                 learner_config=None, logger=None, clock=time.monotonic):
        if mode not in MODES:
            raise ValueError(f"critic learning mode must be one of {MODES}, got {mode!r}")
        from progress_mpc import critic_td
        params = critic_td.load_reward_params(policy)
        if params is None:
            raise ValueError(f"{policy} has no reward weights: export it again with a current export_policy.py "
                             "(the critic's reward is defined by the weights it was trained with)")
        self.planner = planner
        self.mode = mode
        self.logger = logger
        self.clock = clock
        self._wall_distance = wall_distance
        self.radius = float(radius if radius is not None else max(planner.clearance_margin - 0.1, 0.05))
        self.tracker = critic_td.RewardTracker(params)
        self.record_dir = Path(record_dir).expanduser()
        self.recorder = critic_td.StreamRecorder(self.record_dir / 'stream') if mode in ('record', 'both') else None
        self.learner = None
        self.trainer = None
        if mode in ('online', 'both'):
            self.learner = critic_td.CriticLearner(policy, critic_td.CriticTDConfig(**(learner_config or {})))
            self.trainer = critic_td.BackgroundTrainer(self.learner).start()
        self.sink = critic_td.Tee(self.learner, self.recorder)
        self._previous = None  # (s, speed, steer) of the last command that has no reward yet
        self._last_save = clock()
        self.terminations = 0
        self.pushes = 0
        self._announced_rollback = False

    def after_plan(self, x, y, steer, speed):
        """After a planner step at the CoG position (x, y): the observation, with the reward of the previous command."""
        s = float(np.asarray(self.planner.plan_frenet)[0, 0])
        length = float(self.planner.track_length)
        clearance = float(self._wall_distance([[x, y]])[0]) - self.radius
        off_track = clearance < 0.0
        reward = None
        if self._previous is not None:
            prev_s, prev_speed, prev_steer = self._previous
            delta_s = (s - prev_s + 0.5 * length) % length - 0.5 * length
            reward, _ = self.tracker.step(delta_s, clearance, off_track, prev_speed, prev_steer)
        if off_track:  # the previous command ended the episode; the stream restarts once the car is clear again
            if reward is not None:
                self.sink.terminate(reward)
                self.terminations += 1
            self.tracker.reset()
            self._previous = None
        else:
            self.sink.push(self.planner.observation, reward)
            self._previous = (s, float(speed), float(steer))
            self.pushes += 1
        self._take_snapshot()

    def interrupted(self):
        """The planner did not drive the car this cycle (recovery, reset, estimate jump): the stream is cut."""
        if self._previous is not None:  # a stream is running
            self.sink.cut()
        self.tracker.reset()
        self._previous = None

    def _take_snapshot(self):
        """Loads the background trainer's newest critic into the planner (called between planner steps)."""
        if self.trainer is None:
            return
        snapshot = self.trainer.take_snapshot()
        if snapshot is not None:
            self.planner.set_policy_parameters(snapshot)
        if self.learner.rolled_back and not self._announced_rollback:
            self._announced_rollback = True
            if self.logger is not None:
                self.logger.error('critic learning: the TD error ran away, the exported critic is back and learning stopped')
        if self.clock() - self._last_save >= SAVE_SECONDS and self.learner.updates:
            self._last_save = self.clock()
            self.save()

    def save(self):
        """Writes the critic learned so far (a TorchScript policy) to ``record_dir``; returns the path (None if not learning)."""
        if self.learner is None:
            return None
        return self.learner.save(self.record_dir / 'critic_td.ts')

    def diagnostics(self):
        """``{key: value}`` for the controller's diagnostics: what was collected and how the learning goes."""
        out = {'td_pushes': float(self.pushes), 'td_terminations': float(self.terminations)}
        if self.learner is not None:
            m = self.learner.metrics
            out.update({'td_transitions': float(self.learner.transitions), 'td_updates': float(self.learner.updates),
                        'td_error': float(m.get('td_error', float('nan'))), 'td_drift': float(self.learner.drift()),
                        # smoothed TD errors of the learned and the exported critic on the same minibatches: the
                        # learning helps where td_error_ratio (learned / exported) is below 1
                        'td_error_ema': float(m.get('td_error_ema', float('nan'))),
                        'td_error_exported_ema': float(m.get('td_error_exported_ema', float('nan'))),
                        'td_error_ratio': float(m.get('td_error_ema', float('nan'))
                                                / max(m.get('td_error_exported_ema', float('nan')), 1e-12)),
                        'td_rolled_back': float(self.learner.rolled_back)})
        return out

    def close(self):
        """Stops the trainer, writes what is left of the recording and the learned critic."""
        if self.trainer is not None:
            self.trainer.stop()
        if self.recorder is not None:
            self.recorder.flush()
        if self.learner is not None and self.learner.updates:
            self.save()
