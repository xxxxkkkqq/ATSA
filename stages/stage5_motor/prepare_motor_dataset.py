"""Build, pack, and self-check the Phase 5 `ActionMotorHead` visuomotor dataset.

Combines real and closed-loop desktop, mobile, web and game sources into packed
`safetensors` + SQLite + deduplicated image pack shards under
`/data/turing-language-lab/omni-modal/prepared-v3/phase-5-motor/`:

  1. `phase5-omniact` (`Writer/omniact`, MIT): Multi-step real desktop & web `pyautogui`
     action scripts (`click`, `doubleClick`, `rightClick`, `moveTo`, `dragTo`, `scroll`,
     `hotkey`, `press`, `write` -> `TextBurst`) paired with native screenshots.
  2. `phase5-showui-desktop` (`showlab/ShowUI-desktop`): High-resolution Windows, Linux,
     and macOS desktop apps (`terminal`, `text_editor`, `windows_settings`, `windows_files`,
     `linux_desktop`, `linux_files`, `calculator`, etc.) with exact `[x1, y1, x2, y2]` boxes.
  3. `phase5-aguvis-miniwob` (`xlangai/aguvis-stage2`): Multi-step interactive GUI widgets
     with `click`, `write` (`TextBurst`), and `hotkey` (`ctrl+a`, `ctrl+c`, `ctrl+v`) traces.
  4. `phase5-rico-widget-captioning` (`bevaya/RICO-WidgetCaptioning`): Android UI
     widget captions with tap targets at the center of each normalized widget box.
  5. `phase5-screenspot` (`bevaya/ScreenSpot`) -> **strictly routed to
     `test` split** for zero-contamination out-of-distribution desktop/web grounding evaluation,
     plus `procedural_arpg_gui` (`ClosedLoopMotorEnv`) episodes covering isometric dodge/skill
     chords and atomic `TextBurst` form entry.

Strictly runs on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching `cuda:0`.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any
import zipfile

from PIL import Image
import pyarrow.parquet as pq
from safetensors.torch import load_file, save_file
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402
from src.motor_env import (  # noqa: E402
    ClosedLoopMotorEnv,
    MotorChunkSample,
    synthesize_motor_chunks,
)
from src.omni_motor import DEFAULT_CHUNK_HORIZON, NUM_MOTOR_KEYS  # noqa: E402
from tools.prepare_omni_dataset import (  # noqa: E402
    IM_END,
    IM_START,
    format_anchor_span,
    load_omni_tokenizer,
)

DEFAULT_SOURCES_DIR = runtime.SOURCES_DIR
DEFAULT_OUTPUT_DIR = runtime.PREPARED_V3_DIR / "phase-5-motor"

MOTOR_SYSTEM_PROMPT = (
    "You are an omni-modal visuomotor agent. Observe the live screen and emit a grounded "
    "System-2 intent anchor for the 60 Hz System-1 ActionMotorHead."
)


def compress_screen_jpeg(raw_bytes: bytes, max_dim: int = 768) -> tuple[bytes, int, int]:
    """Normalize screenshot into compact high-clarity RGB JPEG (`<= max_dim`) and return `(bytes, orig_w, orig_h)`."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        orig_w, orig_h = im.width, im.height
        rgb = im.convert("RGB")
        if max(orig_w, orig_h) > max_dim:
            scale = float(max_dim) / float(max(orig_w, orig_h))
            nw = max(32, int(round(orig_w * scale)))
            nh = max(32, int(round(orig_h * scale)))
            rgb = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), orig_w, orig_h


def build_motor_prompt_ids(
    tokenizer: Any,
    instruction: str,
    *,
    burst_text: str = "",
    max_prompt_tokens: int = 256,
) -> list[int]:
    anchor = format_anchor_span("image", 1)
    clean_inst = instruction.strip()
    if len(clean_inst) > 360:
        clean_inst = clean_inst[:360].rsplit(" ", 1)[0] + "..."
    burst_suffix = f"\nTextBurst: `{burst_text}`" if burst_text else ""
    chat = (
        f"{IM_START}system\n{MOTOR_SYSTEM_PROMPT}{IM_END}\n"
        f"{IM_START}user\n{anchor}\nTask: {clean_inst}{burst_suffix}{IM_END}\n"
        f"{IM_START}assistant\n"
    )
    ids = tokenizer.encode(chat, add_special_tokens=False)
    if len(ids) > max_prompt_tokens:
        # Preserve image anchor tokens at the front
        ids = ids[:max_prompt_tokens]
    return ids


def parse_pyautogui_call(line: str, img_w: int, img_h: int) -> dict[str, Any] | None:
    """Parse a single `pyautogui.<fn>(...)` statement into normalized `[0, 1]` action descriptor."""
    s = line.strip()
    idx = s.find("pyautogui.")
    if idx < 0:
        return None
    expr_str = s[idx:]
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.Call) or not isinstance(tree.body.func, ast.Attribute):
        return None
    fn = tree.body.func.attr.lower()

    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    for a in tree.body.args:
        try:
            pos_args.append(ast.literal_eval(a))
        except Exception:
            return None
    for kw in tree.body.keywords:
        if kw.arg is None:
            continue
        try:
            kw_args[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            return None

    def _norm_xy(x_val: float, y_val: float) -> tuple[float, float]:
        x_f, y_f = float(x_val), float(y_val)
        if x_f > 1.5 or y_f > 1.5:
            x_f /= max(float(img_w), 1.0)
            y_f /= max(float(img_h), 1.0)
        return max(0.0, min(1.0, x_f)), max(0.0, min(1.0, y_f))

    if fn in ("click", "doubleclick", "rightclick", "moveto", "dragto"):
        x_raw = kw_args.get("x", pos_args[0] if len(pos_args) >= 1 else None)
        y_raw = kw_args.get("y", pos_args[1] if len(pos_args) >= 2 else None)
        if not isinstance(x_raw, (int, float)) or not isinstance(y_raw, (int, float)):
            return None
        nx, ny = _norm_xy(float(x_raw), float(y_raw))
        btn = str(kw_args.get("button", "left")).lower()
        clicks = int(kw_args.get("clicks", 1))
        if fn == "doubleclick" or clicks >= 2:
            kind = "double_click"
        elif fn == "rightclick" or btn == "right":
            kind = "right_click"
        elif fn == "moveto":
            kind = "move"
        elif fn == "dragto":
            kind = "drag"
        else:
            kind = "click"
        return {"kind": kind, "xy": (nx, ny)}

    if fn in ("write", "typewrite"):
        msg = kw_args.get("message", kw_args.get("interval", None))
        if msg is None and pos_args:
            msg = pos_args[0]
        if not isinstance(msg, str) or not msg:
            return None
        return {"kind": "type_text", "text": msg}

    if fn == "press":
        keys_val = kw_args.get("keys", pos_args[0] if pos_args else None)
        if isinstance(keys_val, str):
            klist = [keys_val]
        elif isinstance(keys_val, (list, tuple)):
            klist = [str(k) for k in keys_val]
        else:
            return None
        return {"kind": "hotkey", "keys": klist}

    if fn == "hotkey":
        if "keys" in kw_args and isinstance(kw_args["keys"], (list, tuple)):
            klist = [str(k) for k in kw_args["keys"]]
        else:
            klist = [str(k) for k in pos_args if isinstance(k, str)]
        if not klist:
            return None
        return {"kind": "hotkey", "keys": klist}

    if fn in ("scroll", "vscroll"):
        amt = kw_args.get("clicks", kw_args.get("page", pos_args[0] if pos_args else 0.0))
        if not isinstance(amt, (int, float)):
            return None
        return {"kind": "scroll", "amount": float(amt)}

    return None


class Phase5MotorShardPacker:
    """Deduplicated image pack + `safetensors` motor trajectory shard writer."""

    def __init__(self, output_dir: Path, *, shard_size: int = 2048) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)

        self.pack_path = self.output_dir / "images.pack"
        self._pack_fh = self.pack_path.open("wb")
        self._img_dedup: dict[str, tuple[int, int, int]] = {}  # sha256 -> (image_id, offset, length)
        self._image_split: dict[int, str] = {}
        self.excluded_cross_split_samples = 0

        self.db_path = self.output_dir / "index.sqlite"
        if self.db_path.exists():
            self.db_path.unlink()
        self._con = sqlite3.connect(str(self.db_path))
        self._con.executescript(
            """
            PRAGMA journal_mode = WAL;
            CREATE TABLE images (
                image_id INTEGER PRIMARY KEY,
                sha256 TEXT NOT NULL UNIQUE,
                offset INTEGER NOT NULL,
                length INTEGER NOT NULL
            );
            CREATE TABLE shards (
                shard_id INTEGER PRIMARY KEY,
                split TEXT NOT NULL,
                filename TEXT NOT NULL,
                samples INTEGER NOT NULL,
                tokens INTEGER NOT NULL
            );
            CREATE TABLE samples (
                sample_idx INTEGER PRIMARY KEY,
                split TEXT NOT NULL,
                source_id TEXT NOT NULL,
                action_kind TEXT NOT NULL,
                shard_id INTEGER NOT NULL,
                row_in_shard INTEGER NOT NULL,
                image_id INTEGER NOT NULL,
                has_burst INTEGER NOT NULL,
                burst_text TEXT NOT NULL
            );
            """
        )
        self._buffers: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
        self._shard_id = 0
        self._sample_idx = 0
        self.split_counts: Counter[str] = Counter()
        self.source_counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "dev", "test")}
        self.action_counts: Counter[str] = Counter()

    def register_image(self, raw_image_bytes: bytes) -> tuple[int, int, int]:
        """Deduplicate & store JPEG screenshot, returning `(image_id, orig_w, orig_h)`."""
        digest_raw = hashlib.sha256(raw_image_bytes).hexdigest()
        cached = self._img_dedup.get(digest_raw)
        if cached is not None:
            img_id, orig_w, orig_h = cached
            return img_id, orig_w, orig_h
        jpg_bytes, orig_w, orig_h = compress_screen_jpeg(raw_image_bytes)
        offset = self._pack_fh.tell()
        self._pack_fh.write(jpg_bytes)
        length = len(jpg_bytes)
        img_id = len(self._img_dedup) + 1
        self._img_dedup[digest_raw] = (img_id, orig_w, orig_h)
        self._con.execute(
            "INSERT INTO images VALUES (?, ?, ?, ?)",
            (img_id, digest_raw, offset, length),
        )
        return img_id, orig_w, orig_h

    def add_sample(
        self,
        *,
        split: str,
        source_id: str,
        action_kind: str,
        image_id: int,
        prompt_ids: list[int],
        chunk: MotorChunkSample,
    ) -> bool:
        if self._image_split.setdefault(image_id, split) != split:
            self.excluded_cross_split_samples += 1
            return False
        self._buffers[split].append(
            {
                "source_id": source_id,
                "action_kind": action_kind,
                "image_id": int(image_id),
                "prompt_ids": prompt_ids,
                "chunk": chunk,
            }
        )
        if len(self._buffers[split]) >= self.shard_size:
            self._flush_split(split)
        return True

    def _flush_split(self, split: str) -> None:
        buf = self._buffers[split]
        if not buf:
            return
        self._shard_id += 1
        filename = f"{split}-motor-{self._shard_id:05d}.safetensors"
        shard_path = self.output_dir / filename

        flat_ids: list[int] = []
        cu_seqlens = [0]
        img_ids: list[int] = []
        prev_states: list[torch.Tensor] = []
        target_boxes: list[torch.Tensor] = []
        has_boxes: list[bool] = []
        dx_dys: list[torch.Tensor] = []
        keys_list: list[torch.Tensor] = []
        bursts: list[float] = []

        for row_idx, item in enumerate(buf):
            pids = item["prompt_ids"]
            c: MotorChunkSample = item["chunk"]
            flat_ids.extend(pids)
            cu_seqlens.append(cu_seqlens[-1] + len(pids))
            img_ids.append(item["image_id"])
            prev_states.append(c.prev_state)
            target_boxes.append(c.target_box)
            has_boxes.append(bool(c.has_box))
            dx_dys.append(c.target_dx_dy)
            keys_list.append(c.target_keys)
            bursts.append(float(c.target_burst))

            self._sample_idx += 1
            self.split_counts[split] += 1
            self.source_counts[split][item["source_id"]] += 1
            self.action_counts[item["action_kind"]] += 1
            self._con.execute(
                "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self._sample_idx,
                    split,
                    item["source_id"],
                    item["action_kind"],
                    self._shard_id,
                    row_idx,
                    item["image_id"],
                    1 if c.target_burst >= 0.5 else 0,
                    c.burst_text,
                ),
            )

        tensors = {
            "input_ids": torch.tensor(flat_ids, dtype=torch.int64),
            "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32),
            "image_ids": torch.tensor(img_ids, dtype=torch.int32),
            "prev_state": torch.stack(prev_states, dim=0).to(torch.float32),
            "target_box": torch.stack(target_boxes, dim=0).to(torch.float32),
            "has_box": torch.tensor(has_boxes, dtype=torch.bool),
            "target_dx_dy": torch.stack(dx_dys, dim=0).to(torch.float32),
            "target_keys": torch.stack(keys_list, dim=0).to(torch.float32),
            "target_burst": torch.tensor(bursts, dtype=torch.float32),
        }
        save_file(tensors, str(shard_path))
        self._con.execute(
            "INSERT INTO shards VALUES (?, ?, ?, ?, ?)",
            (self._shard_id, split, filename, len(buf), len(flat_ids)),
        )
        self._con.commit()
        buf.clear()

    def finalize(self) -> dict[str, Any]:
        for sp in ("train", "dev", "test"):
            self._flush_split(sp)
        self._pack_fh.flush()
        os.fsync(self._pack_fh.fileno())
        self._pack_fh.close()
        self._con.commit()
        self._con.close()
        return {
            "unique_images": len(self._img_dedup),
            "images_pack_bytes": self.pack_path.stat().st_size,
            "excluded_cross_split_samples": self.excluded_cross_split_samples,
            "splits": dict(self.split_counts),
            "sources_by_split": {k: dict(v) for k, v in self.source_counts.items()},
            "actions_distribution": dict(self.action_counts),
        }


def ingest_showui_desktop(
    packer: Phase5MotorShardPacker,
    tokenizer: Any,
    sources_dir: Path,
    rng: random.Random,
) -> int:
    return _ingest_grounding(packer, tokenizer, sources_dir, rng, source_id="showui-desktop")


def _grounding_rows(directory: Path, pattern: str) -> Iterator[dict[str, Any]]:
    for path in sorted(directory.glob(pattern)):
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(batch_size=32):
                yield from batch.to_pylist()


def _ingest_grounding(
    packer: Phase5MotorShardPacker,
    tokenizer: Any,
    sources_dir: Path,
    rng: random.Random,
    *,
    source_id: str,
) -> int:
    """Read normalized xyxy boxes and click points from GUI training shards."""
    source_dir = sources_dir / f"phase5-{source_id}"
    added = 0
    for row in _grounding_rows(source_dir, "train-*.parquet"):
        raw_bytes = (row.get("image") or {}).get("bytes")
        inst = str(row.get("instruction") or "").strip()
        bbox = row.get("bbox")
        pt = row.get("point")
        if not raw_bytes or not inst or not bbox or len(bbox) != 4 or not pt or len(pt) != 2:
            continue
        img_id, _, _ = packer.register_image(raw_bytes)
        img_url = str(row.get("image_url") or "")
        split = "dev" if int(hashlib.md5(img_url.encode()).hexdigest()[:8], 16) % 20 == 0 else "train"
        start_xy = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)

        # RICO captions identify tap targets, even for controls named "search".
        kind, burst = "click", ""
        if source_id == "showui-desktop":
            low_inst = inst.lower()
            if any(k in low_inst for k in ("type ", "search", "input", "message", "enter text")):
                kind = "type_text"
                burst = rng.choice(("hello world", "report_2026.pdf", "10042", "python main.py"))
            else:
                draw = rng.random()
                if draw < 0.08:
                    kind, inst = "double_click", f"Double-click: {inst}"
                elif draw < 0.14:
                    kind, inst = "right_click", f"Right-click: {inst}"

        chunks = synthesize_motor_chunks(
            start_xy=start_xy,
            target_xy=(float(pt[0]), float(pt[1])),
            action_kind=kind,
            target_box=bbox,
            burst_text=burst,
        )
        pids = build_motor_prompt_ids(tokenizer, inst, burst_text=burst)
        for ch in chunks:
            added += packer.add_sample(
                split=split,
                source_id=source_id,
                action_kind=kind,
                image_id=img_id,
                prompt_ids=pids,
                chunk=ch,
            )
    return added


def ingest_omniact(
    packer: Phase5MotorShardPacker,
    tokenizer: Any,
    sources_dir: Path,
    rng: random.Random,
) -> int:
    oa_dir = sources_dir / "phase5-omniact"
    zip_path = oa_dir / "data.zip"
    if not zip_path.is_file():
        return 0
    added = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        zset = set(zf.namelist())
        img_cache: dict[str, tuple[int, int, int]] = {}
        for split_name, json_name in (("train", "train.json"), ("dev", "val.json")):
            jpath = oa_dir / json_name
            if not jpath.is_file():
                continue
            entries = json.loads(jpath.read_text(encoding="utf-8"))
            for _, meta in entries.items():
                ip = str(meta.get("image") or "")
                if ip not in zset:
                    ip_alt = ip.replace("screen_", "screen")
                    if ip_alt in zset:
                        ip = ip_alt
                    else:
                        continue
                tp = str(meta.get("task") or "")
                if tp not in zset:
                    continue
                if ip not in img_cache:
                    img_cache[ip] = packer.register_image(zf.read(ip))
                img_id, orig_w, orig_h = img_cache[ip]

                raw_task = zf.read(tp).decode("utf-8", errors="replace")
                lines = [ln.strip() for ln in raw_task.splitlines() if ln.strip()]
                if not lines:
                    continue
                task_desc = re.sub(r"^Task:\s*", "", lines[0], flags=re.IGNORECASE).strip()
                cur_xy = (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))
                for ln in lines[1:]:
                    parsed = parse_pyautogui_call(ln, orig_w, orig_h)
                    if parsed is None:
                        continue
                    pkind = parsed["kind"]
                    if pkind in ("click", "double_click", "right_click", "move"):
                        txy = parsed["xy"]
                        chunks = synthesize_motor_chunks(
                            start_xy=cur_xy,
                            target_xy=txy,
                            action_kind=pkind,
                        )
                        pids = build_motor_prompt_ids(tokenizer, task_desc)
                        cur_xy = txy
                    elif pkind == "drag":
                        end_xy = parsed["xy"]
                        chunks = synthesize_motor_chunks(
                            start_xy=cur_xy,
                            target_xy=cur_xy,
                            action_kind="drag",
                            drag_end_xy=end_xy,
                        )
                        pids = build_motor_prompt_ids(tokenizer, task_desc)
                        cur_xy = end_xy
                    elif pkind == "type_text":
                        txt = str(parsed["text"])
                        chunks = synthesize_motor_chunks(
                            start_xy=cur_xy,
                            target_xy=cur_xy,
                            action_kind="type_text",
                            burst_text=txt,
                        )
                        pids = build_motor_prompt_ids(tokenizer, task_desc, burst_text=txt)
                    elif pkind == "hotkey":
                        chunks = synthesize_motor_chunks(
                            start_xy=cur_xy,
                            target_xy=cur_xy,
                            action_kind="hotkey",
                            hotkey_names=parsed["keys"],
                        )
                        pids = build_motor_prompt_ids(tokenizer, task_desc)
                    elif pkind == "scroll":
                        chunks = synthesize_motor_chunks(
                            start_xy=cur_xy,
                            target_xy=cur_xy,
                            action_kind="scroll",
                            scroll_amount=float(parsed["amount"]),
                        )
                        pids = build_motor_prompt_ids(tokenizer, task_desc)
                    else:
                        continue

                    for ch in chunks:
                        added += packer.add_sample(
                            split=split_name,
                            source_id="omniact-desktop-web",
                            action_kind=pkind,
                            image_id=img_id,
                            prompt_ids=pids,
                            chunk=ch,
                        )
    return added


def ingest_aguvis_miniwob(
    packer: Phase5MotorShardPacker,
    tokenizer: Any,
    sources_dir: Path,
    rng: random.Random,
    *,
    max_rows: int = 8000,
) -> int:
    mw_dir = sources_dir / "phase5-aguvis-miniwob"
    zip_path = mw_dir / "miniwob.zip"
    json_path = mw_dir / "miniwob-l1.json"
    if not zip_path.is_file() or not json_path.is_file():
        return 0
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    rng.shuffle(rows)
    added = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        zset = set(zf.namelist())
        img_cache: dict[str, tuple[int, int, int]] = {}
        for r in rows[:max_rows]:
            im_rel = f"images/{r.get('image', '')}"
            if im_rel not in zset:
                continue
            convs = r.get("conversations") or []
            human_txt = ""
            os_cmd = ""
            for c in convs:
                if c.get("from") == "human":
                    human_txt = str(c.get("value") or "")
                elif c.get("recipient") == "os":
                    os_cmd = str(c.get("value") or "").strip()
            if not human_txt or not os_cmd:
                continue
            m_inst = re.search(r"Instruction:\s*(.*?)(?:\n\nPrevious actions:|$)", human_txt, re.DOTALL)
            inst = m_inst.group(1).strip() if m_inst else human_txt.replace("<image>", "").strip()
            if im_rel not in img_cache:
                img_cache[im_rel] = packer.register_image(zf.read(im_rel))
            img_id, orig_w, orig_h = img_cache[im_rel]
            parsed = parse_pyautogui_call(os_cmd, orig_w, orig_h)
            if parsed is None:
                continue
            split = "dev" if (int(hashlib.md5(im_rel.encode()).hexdigest()[:8], 16) % 20 == 0) else "train"
            sx, sy = rng.uniform(0.08, 0.92), rng.uniform(0.08, 0.92)
            pkind = parsed["kind"]
            if pkind in ("click", "double_click", "right_click"):
                chunks = synthesize_motor_chunks(start_xy=(sx, sy), target_xy=parsed["xy"], action_kind=pkind)
                pids = build_motor_prompt_ids(tokenizer, inst)
            elif pkind == "type_text":
                txt = str(parsed["text"])
                chunks = synthesize_motor_chunks(
                    start_xy=(sx, sy),
                    target_xy=(sx, sy),
                    action_kind="type_text",
                    burst_text=txt,
                )
                pids = build_motor_prompt_ids(tokenizer, inst, burst_text=txt)
            elif pkind == "hotkey":
                chunks = synthesize_motor_chunks(
                    start_xy=(sx, sy),
                    target_xy=(sx, sy),
                    action_kind="hotkey",
                    hotkey_names=parsed["keys"],
                )
                pids = build_motor_prompt_ids(tokenizer, inst)
            else:
                continue

            for ch in chunks:
                added += packer.add_sample(
                    split=split,
                    source_id="aguvis-miniwob",
                    action_kind=pkind,
                    image_id=img_id,
                    prompt_ids=pids,
                    chunk=ch,
                )
    return added


def ingest_screenspot_eval(
    packer: Phase5MotorShardPacker,
    tokenizer: Any,
    sources_dir: Path,
    rng: random.Random,
) -> int:
    added = 0
    for row in _grounding_rows(sources_dir / "phase5-screenspot", "test-*.parquet"):
        raw_bytes = (row.get("image") or {}).get("bytes")
        bbox = row.get("bbox")
        inst = str(row.get("instruction") or "").strip()
        if not raw_bytes or not bbox or len(bbox) != 4 or not inst:
            continue
        img_id, orig_w, orig_h = packer.register_image(raw_bytes)
        x1, y1, x2, y2 = map(float, bbox)
        if max(x1, y1, x2, y2) > 1.5:
            x1, x2 = x1 / orig_w, x2 / orig_w
            y1, y2 = y1 / orig_h, y2 / orig_h
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"Invalid ScreenSpot xyxy box: {bbox}")
        chunks = synthesize_motor_chunks(
            start_xy=(0.5, 0.5),
            target_xy=((x1 + x2) / 2, (y1 + y2) / 2),
            action_kind="click",
            target_box=(x1, y1, x2, y2),
        )
        pids = build_motor_prompt_ids(tokenizer, inst)
        for ch in chunks:
            added += packer.add_sample(
                split="test",
                source_id="screenspot-eval",
                action_kind="click",
                image_id=img_id,
                prompt_ids=pids,
                chunk=ch,
            )
    return added


def ingest_procedural_closed_loop(
    packer: Phase5MotorShardPacker,
    tokenizer: Any,
    *,
    train_episodes: int = 3200,
    dev_episodes: int = 240,
    seed: int = 20261207,
) -> int:
    env = ClosedLoopMotorEnv(width=384, height=256)
    added = 0
    for idx in range(train_episodes + dev_episodes):
        split = "train" if idx < train_episodes else "dev"
        task = env.sample_task(seed * 100_003 + idx)
        img_id, _, _ = packer.register_image(task.png_bytes)
        bx = task.target_box
        tx, ty = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
        if task.mode == "gui_click":
            kind = "click"
            chunks = synthesize_motor_chunks(
                start_xy=task.start_xy, target_xy=(tx, ty), action_kind="click", target_box=bx
            )
            pids = build_motor_prompt_ids(tokenizer, task.instruction)
        elif task.mode == "gui_type":
            kind = "type_text"
            chunks = synthesize_motor_chunks(
                start_xy=task.start_xy,
                target_xy=(tx, ty),
                action_kind="type_text",
                target_box=bx,
                burst_text=task.burst_text,
            )
            pids = build_motor_prompt_ids(tokenizer, task.instruction, burst_text=task.burst_text)
        else:
            kind = "dodge_skill"
            from src.omni_motor import MOTOR_CHANNELS

            req_name = MOTOR_CHANNELS[task.required_key_idx]
            hk = () if req_name == "mouse_right" else (req_name.replace("key_", ""),)
            chunks = synthesize_motor_chunks(
                start_xy=task.start_xy,
                target_xy=(tx, ty),
                action_kind="dodge_skill",
                target_box=bx,
                hotkey_names=hk,
            )
            pids = build_motor_prompt_ids(tokenizer, task.instruction)

        for ch in chunks:
            added += packer.add_sample(
                split=split,
                source_id="procedural-arpg-gui",
                action_kind=kind,
                image_id=img_id,
                prompt_ids=pids,
                chunk=ch,
            )
    return added


def verify_prepared_motor_shards(output_dir: Path) -> dict[str, Any]:
    """Self-verify tensor shapes, finite values, image-pack readability, and kinematic bounds."""
    con = sqlite3.connect(f"file:{output_dir / 'index.sqlite'}?mode=ro", uri=True)
    pack_fd = os.open(output_dir / "images.pack", os.O_RDONLY)
    checked_shards = 0
    checked_samples = 0
    try:
        if con.execute(
            "SELECT 1 FROM samples GROUP BY image_id HAVING COUNT(DISTINCT split) > 1 LIMIT 1"
        ).fetchone() is not None:
            raise ValueError("a motor screenshot occurs in multiple splits")
        shards = con.execute("SELECT shard_id, split, filename, samples FROM shards").fetchall()
        if not shards:
            raise RuntimeError("zero motor shards produced")
        for _, _, fname, n_rows in shards:
            t = load_file(str(output_dir / fname), device="cpu")
            assert int(t["cu_seqlens"].shape[0]) == n_rows + 1
            assert tuple(t["prev_state"].shape) == (n_rows, 2 + NUM_MOTOR_KEYS)
            assert tuple(t["target_box"].shape) == (n_rows, 4)
            assert tuple(t["target_dx_dy"].shape) == (n_rows, DEFAULT_CHUNK_HORIZON, 2)
            assert tuple(t["target_keys"].shape) == (n_rows, DEFAULT_CHUNK_HORIZON, NUM_MOTOR_KEYS)
            assert tuple(t["target_burst"].shape) == (n_rows,)
            for key in ("prev_state", "target_box", "target_dx_dy", "target_keys", "target_burst"):
                if not bool(torch.isfinite(t[key]).all()):
                    raise FloatingPointError(f"non-finite tensor {key} in {fname}")
            assert float(t["target_dx_dy"].abs().max().item()) <= 1.0 + 1e-6
            # Spot-check first image decode from `images.pack`
            first_img_id = int(t["image_ids"][0].item())
            off, length = con.execute(
                "SELECT offset, length FROM images WHERE image_id = ?", (first_img_id,)
            ).fetchone()
            raw = os.pread(pack_fd, int(length), int(off))
            with Image.open(io.BytesIO(raw)) as im:
                assert im.width >= 32 and im.height >= 32
            checked_shards += 1
            checked_samples += int(n_rows)
    finally:
        os.close(pack_fd)
        con.close()
    return {"verified_shards": checked_shards, "verified_samples": checked_samples}


def build_phase5_motor_dataset(
    *,
    sources_dir: Path = DEFAULT_SOURCES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = 20261207,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    tokenizer = load_omni_tokenizer()
    packer = Phase5MotorShardPacker(output_dir, shard_size=2048)

    n_ss = ingest_screenspot_eval(packer, tokenizer, sources_dir, rng)
    print(f"[Phase 5 Prep] screenspot-eval chunks: {n_ss}", flush=True)
    n_showui = ingest_showui_desktop(packer, tokenizer, sources_dir, rng)
    print(f"[Phase 5 Prep] showui-desktop chunks: {n_showui}", flush=True)
    n_omniact = ingest_omniact(packer, tokenizer, sources_dir, rng)
    print(f"[Phase 5 Prep] omniact-desktop-web chunks: {n_omniact}", flush=True)
    n_miniwob = ingest_aguvis_miniwob(packer, tokenizer, sources_dir, rng)
    print(f"[Phase 5 Prep] aguvis-miniwob chunks: {n_miniwob}", flush=True)
    n_rico = _ingest_grounding(packer, tokenizer, sources_dir, rng, source_id="rico-widget-captioning")
    print(f"[Phase 5 Prep] rico-widget-captioning chunks: {n_rico}", flush=True)
    n_proc = ingest_procedural_closed_loop(packer, tokenizer, seed=seed)
    print(f"[Phase 5 Prep] procedural-arpg-gui chunks: {n_proc}", flush=True)

    stats = packer.finalize()
    ver = verify_prepared_motor_shards(output_dir)
    manifest = {
        "schema": "omni-phase5-motor-dataset-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "horizon": DEFAULT_CHUNK_HORIZON,
        "num_motor_keys": NUM_MOTOR_KEYS,
        **stats,
        **ver,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    build_phase5_motor_dataset(
        sources_dir=args.sources_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
