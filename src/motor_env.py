"""Minimum-jerk kinematics & sub-millisecond closed-loop GUI/Game micro-environment for Phase 5.

Provides:
  1. Minimum-jerk (`10*tau^3 - 15*tau^4 + 6*tau^5`) trajectory synthesis converting
     desktop/web/game actions (`click`, `double_click`, `right_click`, `drag`, `scroll`,
     `hotkey`, `type_text`, `move`) into `K=4` `ActionMotorHead` supervision chunks.
  2. `ClosedLoopMotorEnv`: Fast (`< 1 ms/step`) Pillow/NumPy deterministic closed-loop
     desktop GUI & isometric dodge-and-aim micro-environment for Stage 5B RLOO policy
     optimization and closed-loop hit-rate evaluation without live OS side effects.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import random
from typing import Sequence

from PIL import Image, ImageDraw
import torch

from src.omni_motor import (
    DEFAULT_CHUNK_HORIZON,
    MOTOR_CHANNELS,
    NUM_MOTOR_KEYS,
)

CHANNEL_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(MOTOR_CHANNELS)}

KEY_NAME_MAP: dict[str, str] = {
    "shift": "key_shift",
    "shiftleft": "key_shift",
    "shiftright": "key_shift",
    "ctrl": "key_ctrl",
    "control": "key_ctrl",
    "ctrlleft": "key_ctrl",
    "cmd": "key_ctrl",
    "command": "key_ctrl",
    "win": "key_ctrl",
    "alt": "key_alt",
    "altleft": "key_alt",
    "option": "key_alt",
    "enter": "key_enter",
    "return": "key_enter",
    "esc": "key_esc",
    "escape": "key_esc",
    "tab": "key_tab",
    "space": "key_space",
    "spacebar": "key_space",
    "backspace": "key_backspace",
    "delete": "key_backspace",
    "w": "key_w",
    "up": "key_w",
    "a": "key_a",
    "left": "key_a",
    "s": "key_s",
    "down": "key_s",
    "d": "key_d",
    "right": "key_d",
    "q": "key_q",
    "e": "key_e",
    "r": "key_r",
    "1": "key_1",
    "2": "key_2",
    "3": "key_3",
    "4": "key_4",
}


def minimum_jerk_waypoints(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    num_steps: int,
) -> list[tuple[float, float]]:
    """Compute `num_steps + 1` minimum-jerk waypoints from `start_xy` to `end_xy`."""
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")
    x0, y0 = float(start_xy[0]), float(start_xy[1])
    x1, y1 = float(end_xy[0]), float(end_xy[1])
    pts: list[tuple[float, float]] = []
    for step in range(num_steps + 1):
        tau = float(step) / float(num_steps)
        s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
        px = max(0.0, min(1.0, x0 + (x1 - x0) * s))
        py = max(0.0, min(1.0, y0 + (y1 - y0) * s))
        pts.append((px, py))
    return pts


@dataclass(frozen=True)
class MotorChunkSample:
    prev_state: torch.Tensor  # [26] float32: [cursor_x, cursor_y, 24 prev keys]
    target_box: torch.Tensor  # [4] float32: [x1, y1, x2, y2] in [0, 1]
    has_box: bool
    target_dx_dy: torch.Tensor  # [K, 2] float32 in [-1, 1]
    target_keys: torch.Tensor  # [K, 24] float32 in {0, 1}
    target_burst: float  # 1.0 when atomic TextBurst fires at chunk start, else 0.0
    burst_text: str = ""


def synthesize_motor_chunks(
    *,
    start_xy: tuple[float, float],
    target_xy: tuple[float, float],
    action_kind: str,
    target_box: Sequence[float] | None = None,
    drag_end_xy: tuple[float, float] | None = None,
    hotkey_names: Sequence[str] = (),
    scroll_amount: float = 0.0,
    burst_text: str = "",
    horizon: int = DEFAULT_CHUNK_HORIZON,
) -> list[MotorChunkSample]:
    """Convert a grounded GUI/game action into 1-3 `K`-step minimum-jerk chunks.

    - Distant cursor jumps (`dist > 0.22`) split smoothly across 2 chunks (`8` ticks = `133 ms` at 60 Hz)
      so the policy learns both ballistic approach chunks (no click yet) and terminal precision
      arrival + click/chord/TextBurst chunks.
    - Drag actions emit an approach/press chunk followed by a held-left-button drag chunk.
    """
    if horizon < 2:
        raise ValueError("horizon must be >= 2")
    sx = max(0.0, min(1.0, float(start_xy[0])))
    sy = max(0.0, min(1.0, float(start_xy[1])))
    tx = max(0.0, min(1.0, float(target_xy[0])))
    ty = max(0.0, min(1.0, float(target_xy[1])))

    if target_box is not None and len(target_box) == 4:
        bx = [max(0.0, min(1.0, float(v))) for v in target_box]
        if bx[2] <= bx[0]:
            bx[0] = max(0.0, tx - 0.02)
            bx[2] = min(1.0, tx + 0.02)
        if bx[3] <= bx[1]:
            bx[1] = max(0.0, ty - 0.02)
            bx[3] = min(1.0, ty + 0.02)
        box_t = torch.tensor(bx, dtype=torch.float32)
        has_box = True
    else:
        box_t = torch.tensor(
            [max(0.0, tx - 0.025), max(0.0, ty - 0.025), min(1.0, tx + 0.025), min(1.0, ty + 0.025)],
            dtype=torch.float32,
        )
        has_box = False

    dist = math.hypot(tx - sx, ty - sy)
    num_move_chunks = 2 if dist > 0.24 else 1
    total_steps = num_move_chunks * horizon

    # Terminal step of approach lands at target on step `total_steps - 1` so final slot executes click/chord cleanly
    move_steps = max(1, total_steps - 1)
    waypoints = minimum_jerk_waypoints((sx, sy), (tx, ty), move_steps)
    while len(waypoints) <= total_steps:
        waypoints.append((tx, ty))

    all_deltas: list[tuple[float, float]] = []
    for i in range(total_steps):
        dx = max(-1.0, min(1.0, waypoints[i + 1][0] - waypoints[i][0]))
        dy = max(-1.0, min(1.0, waypoints[i + 1][1] - waypoints[i][1]))
        all_deltas.append((dx, dy))

    all_keys = torch.zeros(total_steps, NUM_MOTOR_KEYS, dtype=torch.float32)
    kind = action_kind.lower().strip()
    last = total_steps - 1

    if kind == "click":
        all_keys[last, CHANNEL_INDEX["mouse_left"]] = 1.0
    elif kind == "right_click":
        all_keys[last, CHANNEL_INDEX["mouse_right"]] = 1.0
    elif kind == "double_click":
        # Two distinct left-click pulses separated by release frame (`last - 2` and `last`)
        if total_steps >= 3:
            all_keys[last - 2, CHANNEL_INDEX["mouse_left"]] = 1.0
        all_keys[last, CHANNEL_INDEX["mouse_left"]] = 1.0
    elif kind == "type_text":
        # Click focus if needed on move, then fire TextBurst on dedicated post-arrival chunk or final slot
        all_keys[last, CHANNEL_INDEX["mouse_left"]] = 1.0
    elif kind == "scroll":
        ch = "scroll_up" if scroll_amount >= 0.0 else "scroll_down"
        all_keys[last - 1 : total_steps, CHANNEL_INDEX[ch]] = 1.0
    elif kind == "hotkey":
        for kname in hotkey_names:
            mapped = KEY_NAME_MAP.get(kname.lower().strip())
            if mapped is not None:
                all_keys[last, CHANNEL_INDEX[mapped]] = 1.0
    elif kind == "drag":
        all_keys[last, CHANNEL_INDEX["mouse_left"]] = 1.0
    elif kind == "dodge_skill":
        # Isometric ARPG move + right-click / skill chord
        all_keys[last, CHANNEL_INDEX["mouse_right"]] = 1.0
        for kname in hotkey_names:
            mapped = KEY_NAME_MAP.get(kname.lower().strip())
            if mapped is not None:
                all_keys[last, CHANNEL_INDEX[mapped]] = 1.0

    samples: list[MotorChunkSample] = []
    prev_keys = torch.zeros(NUM_MOTOR_KEYS, dtype=torch.float32)
    cur_xy = (sx, sy)

    for c_idx in range(num_move_chunks):
        sl = slice(c_idx * horizon, (c_idx + 1) * horizon)
        chunk_dx_dy = torch.tensor(all_deltas[sl], dtype=torch.float32)
        chunk_keys = all_keys[sl].clone()
        prev_state = torch.cat(
            (torch.tensor([cur_xy[0], cur_xy[1]], dtype=torch.float32), prev_keys), dim=0
        )
        samples.append(
            MotorChunkSample(
                prev_state=prev_state,
                target_box=box_t.clone(),
                has_box=has_box,
                target_dx_dy=chunk_dx_dy,
                target_keys=chunk_keys,
                target_burst=0.0,
                burst_text="",
            )
        )
        cur_xy = waypoints[(c_idx + 1) * horizon]
        prev_keys = chunk_keys[-1].clone()

    if kind == "type_text" and burst_text:
        # Emit atomic TextBurst chunk once cursor is focused inside the input widget
        burst_keys = torch.zeros(horizon, NUM_MOTOR_KEYS, dtype=torch.float32)
        if burst_text.endswith("\n"):
            burst_keys[-1, CHANNEL_INDEX["key_enter"]] = 1.0
        prev_state = torch.cat(
            (torch.tensor([tx, ty], dtype=torch.float32), prev_keys), dim=0
        )
        samples.append(
            MotorChunkSample(
                prev_state=prev_state,
                target_box=box_t.clone(),
                has_box=has_box,
                target_dx_dy=torch.zeros(horizon, 2, dtype=torch.float32),
                target_keys=burst_keys,
                target_burst=1.0,
                burst_text=burst_text.rstrip("\n"),
            )
        )
    elif kind == "drag" and drag_end_xy is not None:
        ex = max(0.0, min(1.0, float(drag_end_xy[0])))
        ey = max(0.0, min(1.0, float(drag_end_xy[1])))
        drag_pts = minimum_jerk_waypoints((tx, ty), (ex, ey), horizon)
        drag_deltas = [
            (
                max(-1.0, min(1.0, drag_pts[i + 1][0] - drag_pts[i][0])),
                max(-1.0, min(1.0, drag_pts[i + 1][1] - drag_pts[i][1])),
            )
            for i in range(horizon)
        ]
        drag_keys = torch.zeros(horizon, NUM_MOTOR_KEYS, dtype=torch.float32)
        # Hold left mouse button for first `horizon - 1` frames, release on final frame
        drag_keys[:-1, CHANNEL_INDEX["mouse_left"]] = 1.0
        prev_state = torch.cat(
            (torch.tensor([tx, ty], dtype=torch.float32), prev_keys), dim=0
        )
        samples.append(
            MotorChunkSample(
                prev_state=prev_state,
                target_box=box_t.clone(),
                has_box=has_box,
                target_dx_dy=torch.tensor(drag_deltas, dtype=torch.float32),
                target_keys=drag_keys,
                target_burst=0.0,
                burst_text="",
            )
        )

    return samples


@dataclass
class ClosedLoopMotorTask:
    task_id: str
    mode: str  # "gui_click" | "gui_type" | "arpg_dodge_skill"
    instruction: str
    target_box: tuple[float, float, float, float]
    hazard_xy_r: tuple[float, float, float] | None
    required_key_idx: int
    require_burst: bool
    burst_text: str
    start_xy: tuple[float, float]
    png_bytes: bytes


class ClosedLoopMotorEnv:
    """Deterministic `< 1 ms/step` GUI & isometric ARPG micro-environment for Stage 5B RLOO."""

    def __init__(self, width: int = 384, height: int = 256) -> None:
        self.width = int(width)
        self.height = int(height)

    def sample_task(self, seed: int) -> ClosedLoopMotorTask:
        rng = random.Random(seed)
        mode = rng.choice(("gui_click", "gui_type", "arpg_dodge_skill"))
        sx = rng.uniform(0.08, 0.92)
        sy = rng.uniform(0.08, 0.92)

        img = Image.new("RGB", (self.width, self.height), (28, 32, 42))
        draw = ImageDraw.Draw(img)

        if mode in ("gui_click", "gui_type"):
            # Render realistic multi-window desktop layout with distractor buttons & target widget
            draw.rectangle([0, 0, self.width - 1, 22], fill=(45, 52, 68))
            for d_idx in range(4):
                dx1 = rng.uniform(0.06, 0.78)
                dy1 = rng.uniform(0.12, 0.80)
                dw = rng.uniform(0.10, 0.18)
                dh = rng.uniform(0.07, 0.12)
                draw.rectangle(
                    [
                        int(dx1 * self.width),
                        int(dy1 * self.height),
                        int((dx1 + dw) * self.width),
                        int((dy1 + dh) * self.height),
                    ],
                    fill=(64 + d_idx * 10, 72, 90),
                    outline=(110, 120, 145),
                )

            bw = rng.uniform(0.10, 0.20) if mode == "gui_click" else rng.uniform(0.22, 0.36)
            bh = rng.uniform(0.07, 0.13)
            bx1 = rng.uniform(0.06, 0.94 - bw)
            by1 = rng.uniform(0.12, 0.90 - bh)
            bx2, by2 = bx1 + bw, by1 + bh
            color = (46, 134, 222) if mode == "gui_click" else (240, 244, 250)
            outline = (180, 220, 255) if mode == "gui_click" else (56, 120, 210)
            draw.rectangle(
                [
                    int(bx1 * self.width),
                    int(by1 * self.height),
                    int(bx2 * self.width),
                    int(by2 * self.height),
                ],
                fill=color,
                outline=outline,
                width=2,
            )
            # Render visible cursor cross at start_xy
            cx_px, cy_px = int(sx * self.width), int(sy * self.height)
            draw.ellipse([cx_px - 4, cy_px - 4, cx_px + 4, cy_px + 4], fill=(255, 230, 80))

            buf = io.BytesIO()
            img.save(buf, format="PNG")
            if mode == "gui_click":
                return ClosedLoopMotorTask(
                    task_id=f"env_click:{seed}",
                    mode=mode,
                    instruction="Move the cursor into the highlighted blue action button and left-click it.",
                    target_box=(bx1, by1, bx2, by2),
                    hazard_xy_r=None,
                    required_key_idx=CHANNEL_INDEX["mouse_left"],
                    require_burst=False,
                    burst_text="",
                    start_xy=(sx, sy),
                    png_bytes=buf.getvalue(),
                )
            payload = rng.choice(("git status", "pytest -q", "10243", "SELECT * FROM users;"))
            return ClosedLoopMotorTask(
                task_id=f"env_type:{seed}",
                mode=mode,
                instruction=f"Click the bright input field and dispatch TextBurst `{payload}`.",
                target_box=(bx1, by1, bx2, by2),
                hazard_xy_r=None,
                required_key_idx=CHANNEL_INDEX["mouse_left"],
                require_burst=True,
                burst_text=payload,
                start_xy=(sx, sy),
                png_bytes=buf.getvalue(),
            )

        # Isometric ARPG combat/navigation scene: red hazard circle + emerald target boss/shrine
        img = Image.new("RGB", (self.width, self.height), (24, 28, 24))
        draw = ImageDraw.Draw(img)
        hx, hy, hr = rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75), rng.uniform(0.08, 0.13)
        draw.ellipse(
            [
                int((hx - hr) * self.width),
                int((hy - hr) * self.height),
                int((hx + hr) * self.width),
                int((hy + hr) * self.height),
            ],
            fill=(165, 38, 44),
            outline=(255, 95, 95),
            width=2,
        )
        # Place target away from hazard center
        for _ in range(20):
            tx = rng.uniform(0.12, 0.88)
            ty = rng.uniform(0.12, 0.88)
            if math.hypot(tx - hx, ty - hy) > hr + 0.14:
                break
        rad = 0.055
        bx1, by1, bx2, by2 = max(0.0, tx - rad), max(0.0, ty - rad), min(1.0, tx + rad), min(1.0, ty + rad)
        draw.ellipse(
            [
                int(bx1 * self.width),
                int(by1 * self.height),
                int(bx2 * self.width),
                int(by2 * self.height),
            ],
            fill=(36, 178, 108),
            outline=(150, 255, 195),
            width=2,
        )
        skill_name = rng.choice(("key_q", "key_e", "key_r", "mouse_right"))
        cx_px, cy_px = int(sx * self.width), int(sy * self.height)
        draw.ellipse([cx_px - 4, cy_px - 4, cx_px + 4, cy_px + 4], fill=(255, 230, 80))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        label = skill_name.replace("key_", "skill ").replace("mouse_right", "right-click")
        return ClosedLoopMotorTask(
            task_id=f"env_arpg:{seed}",
            mode=mode,
            instruction=f"Avoid the red AoE hazard, aim at the green target, and trigger `{label}`.",
            target_box=(bx1, by1, bx2, by2),
            hazard_xy_r=(hx, hy, hr),
            required_key_idx=CHANNEL_INDEX[skill_name],
            require_burst=False,
            burst_text="",
            start_xy=(sx, sy),
            png_bytes=buf.getvalue(),
        )

    @staticmethod
    def evaluate_rollout_chunks(
        task: ClosedLoopMotorTask,
        chunks_dx_dy: Sequence[torch.Tensor],
        chunks_keys: Sequence[torch.Tensor],
        chunks_burst: Sequence[bool],
    ) -> dict[str, float]:
        """Simulate cursor kinematics over emitted chunks and compute verifiable `[0, 1]` reward."""
        cx, cy = task.start_xy
        bx1, by1, bx2, by2 = task.target_box
        target_cx, target_cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)

        hit_target_key = False
        triggered_burst_in_box = False
        false_clicks_outside = 0
        hazard_violations = 0
        total_jerk_pen = 0.0
        prev_dx, prev_dy = 0.0, 0.0

        for dx_dy_t, keys_t, burst_flag in zip(chunks_dx_dy, chunks_keys, chunks_burst):
            in_box_start = (bx1 <= cx <= bx2) and (by1 <= cy <= by2)
            if burst_flag and in_box_start:
                triggered_burst_in_box = True
            dx_dy_list = dx_dy_t.detach().cpu().tolist()
            keys_list = keys_t.detach().cpu().tolist()
            for step_delta, step_keys in zip(dx_dy_list, keys_list):
                dx, dy = float(step_delta[0]), float(step_delta[1])
                total_jerk_pen += math.hypot(dx - prev_dx, dy - prev_dy)
                prev_dx, prev_dy = dx, dy
                cx = max(0.0, min(1.0, cx + dx))
                cy = max(0.0, min(1.0, cy + dy))
                in_box = (bx1 <= cx <= bx2) and (by1 <= cy <= by2)
                if task.hazard_xy_r is not None:
                    hx, hy, hr = task.hazard_xy_r
                    if math.hypot(cx - hx, cy - hy) < hr * 0.85:
                        hazard_violations += 1
                pressed_req = bool(step_keys[task.required_key_idx] >= 0.5)
                if pressed_req:
                    if in_box:
                        hit_target_key = True
                    else:
                        false_clicks_outside += 1

        final_dist = math.hypot(cx - target_cx, cy - target_cy)
        proximity_bonus = max(0.0, 0.25 * (1.0 - min(1.0, final_dist / 0.5)))

        if task.require_burst:
            success = hit_target_key and triggered_burst_in_box
        else:
            success = hit_target_key

        if success:
            penalty = 0.08 * min(3, false_clicks_outside) + 0.10 * min(3, hazard_violations)
            smooth_pen = min(0.10, 0.015 * max(0.0, total_jerk_pen - 1.2))
            reward = max(0.55, 1.0 - penalty - smooth_pen)
        else:
            reward = max(0.0, proximity_bonus - 0.05 * min(3, hazard_violations))

        return {
            "reward": float(reward),
            "success": 1.0 if success else 0.0,
            "final_dist": float(final_dist),
            "false_clicks": float(false_clicks_outside),
            "hazard_hits": float(hazard_violations),
        }
