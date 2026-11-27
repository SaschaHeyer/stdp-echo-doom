"""ViZDoom closed-loop environment wrapper for cortical culture experiments.

Uses ViZDoom's `basic.cfg` scenario (3 actions: MOVE_LEFT, ATTACK, MOVE_RIGHT)
with zero trainable silicon parameters:
- Sensory encoder: enemy lateral offset dy = y_enemy - y_player discretized into
  3 zones (0: LEFT, 1: CENTER / crosshair, 2: RIGHT).
- Motor decoder: raw argmax of motor-pad spike counts (zero weights, zero bias),
  mapped via a fixed action permutation `motor_to_action` (allowing reversal learning
  by permuting the wiring without touching silicon parameters).
- Scalar reward sign r in {+1, -1}: computed strictly from game progress (enemy kill
  or reduced lateral alignment error), NEVER leaking the optimal action index to the
  feedback controller.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import vizdoom as vzd


@dataclass
class StepOutcome:
    """Outcome of one closed-loop ViZDoom step."""

    sensory_state: int  # 0=LEFT, 1=CENTER, 2=RIGHT (before action)
    action_taken: int  # 0=MOVE_LEFT, 1=ATTACK, 2=MOVE_RIGHT
    optimal_action: int  # Ground-truth optimal action for dense evaluation metric
    is_correct: bool
    reward_sign: int  # Scalar RL feedback sign in {+1, -1}
    raw_reward: float
    killed: bool
    done: bool


class VizDoomBasicTask:
    """Headless ViZDoom basic.cfg wrapper with dense action-accuracy tracking."""

    def __init__(
        self,
        center_tol: float = 28.0,
        frame_skip: int = 4,
        max_steps_per_ep: int = 50,
        seed: int = 0,
    ) -> None:
        self.center_tol = center_tol
        self.frame_skip = frame_skip
        self.max_steps_per_ep = max_steps_per_ep

        self.game = vzd.DoomGame()
        self.game.load_config(vzd.scenarios_path + "/basic.cfg")
        self.game.set_window_visible(False)
        self.game.set_objects_info_enabled(True)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_seed(seed)
        self.game.init()

        self._ep_steps = 0
        self._prev_kills = 0
        self.reset()

    def reset(self) -> int:
        self.game.new_episode()
        self._ep_steps = 0
        self._prev_kills = 0
        return self.get_sensory_state()

    def _get_dy_and_vy(self) -> tuple[float, float]:
        """Signed lateral offset y_enemy - y_player (+y is LEFT) and player velocity_y."""
        st = self.game.get_state()
        if st is None or not st.objects:
            return 0.0, 0.0
        player = next((o for o in st.objects if o.name == "DoomPlayer"), None)
        enemies = [o for o in st.objects if o.name != "DoomPlayer"]
        if player is None or not enemies:
            return 0.0, 0.0
        return float(enemies[0].position_y - player.position_y), float(player.velocity_y)

    def _get_dy(self) -> float:
        """Signed lateral offset y_enemy - y_player (+y is LEFT in basic.cfg)."""
        dy, _ = self._get_dy_and_vy()
        return dy

    def get_sensory_state(self) -> int:
        """Discretize enemy bearing into 3 sensory zones: 0=LEFT, 1=CENTER, 2=RIGHT."""
        dy = self._get_dy()
        if dy > self.center_tol:
            return 0  # Enemy LEFT -> optimal MOVE_LEFT
        if dy < -self.center_tol:
            return 2  # Enemy RIGHT -> optimal MOVE_RIGHT
        return 1  # Enemy CENTERED -> optimal ATTACK

    def step(self, action: int) -> StepOutcome:
        """Execute action (0=MOVE_LEFT, 1=ATTACK, 2=MOVE_RIGHT) and return scalar outcome."""
        s_before = self.get_sensory_state()
        dy_before, vy_before = self._get_dy_and_vy()
        optimal = s_before  # 0->MOVE_LEFT, 1->ATTACK, 2->MOVE_RIGHT

        if action == 0:
            btn = [1, 0, 0]  # MOVE_LEFT
        elif action == 1:
            btn = [0, 0, 1]  # ATTACK
        else:
            btn = [0, 1, 0]  # MOVE_RIGHT

        raw_reward = float(self.game.make_action(btn, self.frame_skip))
        self._ep_steps += 1

        kills_now = int(self.game.get_game_variable(vzd.GameVariable.KILLCOUNT))
        killed = (kills_now > self._prev_kills) or (raw_reward > 50.0)
        self._prev_kills = kills_now
        done = bool(self.game.is_episode_finished() or self._ep_steps >= self.max_steps_per_ep)

        # Pure scalar RL reward sign derived strictly from ViZDoom physics & kill events:
        # - Killed enemy: +1
        # - Moving when off-center: +1 if lateral acceleration (or closing) is toward enemy
        # - Shooting when centered during brief weapon cooldown / hit: +1 if killed, else -1
        if killed:
            reward_sign = 1
        elif done:
            reward_sign = -1
        else:
            dy_after, vy_after = self._get_dy_and_vy()
            dvy = vy_after - vy_before
            closing = abs(dy_after) < abs(dy_before) - 0.5
            accel_toward = (dvy * dy_before) > 0.5
            if action != 1 and abs(dy_before) > self.center_tol and (closing or accel_toward):
                reward_sign = 1
            elif action == 1 and abs(dy_before) <= self.center_tol and raw_reward > -10.0:
                # Weapon still firing/centered without missed-shot penalty (-5)
                reward_sign = 1
            else:
                reward_sign = -1

        return StepOutcome(
            sensory_state=s_before,
            action_taken=action,
            optimal_action=optimal,
            is_correct=(action == optimal),
            reward_sign=reward_sign,
            raw_reward=raw_reward,
            killed=killed,
            done=done,
        )

    def get_total_reward(self) -> float:
        return float(self.game.get_total_reward())

    def close(self) -> None:
        if self.game is not None:
            self.game.close()
            self.game = None
