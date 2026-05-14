#!/usr/bin/env python3
"""Parse spreader position logs and plot field curves.

Example:
  python3 tools/spreader_position_log_plot.py \
    --log-file /path/to/your.log \
    --keyword "fusion(pose) ok:" \
    --fields plc_h z x y theta zeta imu_pitch imu_roll imu_yaw kps infer pnp sync_ts
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import signal
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Pattern, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LINE_RE = re.compile(r"^\[(?P<ts>[^\]]+)\]\[[^\]]+\]\[[^\]]+\]\s*(?P<msg>.*)$")
NUM_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
STOP_REQUESTED = False


@dataclass
class ParsedRow:
    ts: datetime
    values: Dict[str, float]


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"[WARN] signal received ({signum}), will stop gracefully...")


def install_signal_handlers() -> None:
    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)


def parse_datetime(ts_text: str) -> Optional[datetime]:
    ts_text = ts_text.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(ts_text, fmt)
        except ValueError:
            pass
    return None


def parse_numeric(raw_value: str) -> Optional[float]:
    m = NUM_RE.match(raw_value)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def parse_kv_text(kv_text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in kv_text.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        parsed = parse_numeric(value.strip())
        if key and parsed is not None:
            out[key] = parsed
    return out


def build_keyword_matcher(keyword: str, mode: str) -> Pattern[str]:
    if mode == "literal":
        return re.compile(re.escape(keyword))
    if mode == "wildcard":
        # wildcard mode: '*' means any chars, other chars are treated literally
        pattern = re.escape(keyword).replace(r"\*", ".*")
        return re.compile(pattern)
    return re.compile(keyword)


def extract_rows(log_file: Path, keyword: str, mode: str) -> List[ParsedRow]:
    rows: List[ParsedRow] = []
    matcher = build_keyword_matcher(keyword=keyword, mode=mode)
    with log_file.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line_match = matcher.search(line)
            if not line_match:
                continue

            lm = LINE_RE.match(line.strip())
            if not lm:
                continue

            ts = parse_datetime(lm.group("ts"))
            if ts is None:
                continue

            msg = lm.group("msg")
            msg_match = matcher.search(msg)
            if not msg_match:
                continue
            kv_text = msg[msg_match.end():]
            values = parse_kv_text(kv_text)
            if values:
                rows.append(ParsedRow(ts=ts, values=values))

    rows.sort(key=lambda r: r.ts)
    return rows


def collect_fields(rows: Iterable[ParsedRow]) -> List[str]:
    fields = set()
    for row in rows:
        fields.update(row.values.keys())
    return sorted(fields)


def write_csv(rows: List[ParsedRow], fields: List[str], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "timestamp", *fields])
        for idx, row in enumerate(rows):
            record = [idx, row.ts.strftime("%Y-%m-%d %H:%M:%S")]
            for field in fields:
                value = row.values.get(field, "")
                record.append(value)
            writer.writerow(record)


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", name)


def plot_each_field(rows: List[ParsedRow], fields: List[str], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    x = list(range(len(rows)))
    saved_paths: List[Path] = []

    for field in fields:
        y: List[float] = []
        x_valid: List[int] = []
        for idx, row in enumerate(rows):
            if field in row.values:
                x_valid.append(idx)
                y.append(row.values[field])

        if not y:
            continue

        fig = plt.figure(figsize=(10, 4), dpi=120)
        ax = fig.add_subplot(111)
        ax.plot(x_valid, y, linewidth=1.2)
        ax.set_title(field)
        ax.set_xlabel("time-ordered index")
        ax.set_ylabel(field)
        ax.grid(True, linestyle="--", alpha=0.35)

        output_file = out_dir / f"{sanitize_filename(field)}.png"
        fig.tight_layout()
        fig.savefig(str(output_file))
        plt.close(fig)
        saved_paths.append(output_file)

    # Also create one combined plot for quick overview.
    if fields:
        fig = plt.figure(figsize=(12, 6), dpi=120)
        ax = fig.add_subplot(111)
        drew = False
        for field in fields:
            y = []
            x_valid = []
            for idx, row in enumerate(rows):
                if field in row.values:
                    x_valid.append(idx)
                    y.append(row.values[field])
            if y:
                drew = True
                ax.plot(x_valid, y, linewidth=1.0, label=field)

        if drew:
            ax.set_title("all fields")
            ax.set_xlabel("time-ordered index")
            ax.set_ylabel("value")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=8, ncol=2)
            combined_path = out_dir / "all_fields.png"
            fig.tight_layout()
            fig.savefig(str(combined_path))
            saved_paths.append(combined_path)
        plt.close(fig)

    return saved_paths


def infer_sync_ts_scale(sync_values: List[float]) -> float:
    # Auto detect timestamp unit and normalize to seconds.
    max_abs = max(abs(v) for v in sync_values)
    if max_abs > 1e17:
        return 1e-9  # ns -> s
    if max_abs > 1e14:
        return 1e-6  # us -> s
    if max_abs > 1e11:
        return 1e-3  # ms -> s
    return 1.0


def build_sync_ts_series(
    rows: List[ParsedRow],
    fields: List[str],
    sync_field: str,
    step_seconds: int,
    max_seconds: int,
) -> Tuple[List[int], Dict[str, List[Optional[float]]]]:
    raw_sync = [row.values[sync_field] for row in rows if sync_field in row.values]
    if not raw_sync:
        return [], {}

    scale = infer_sync_ts_scale(raw_sync)
    first_sec = raw_sync[0] * scale

    bucket_values: Dict[int, Dict[str, List[float]]] = {}
    for row in rows:
        if sync_field not in row.values:
            continue
        rel_sec = row.values[sync_field] * scale - first_sec
        if rel_sec < 0:
            continue

        bucket = int(rel_sec // step_seconds) * step_seconds
        if bucket not in bucket_values:
            bucket_values[bucket] = {}

        for field in fields:
            if field == sync_field:
                continue
            if field not in row.values:
                continue
            bucket_values[bucket].setdefault(field, []).append(row.values[field])

    if not bucket_values:
        return [], {}

    x_seconds = list(range(0, max(bucket_values.keys()) + 1, step_seconds))
    field_series: Dict[str, List[Optional[float]]] = {}
    for field in fields:
        if field == sync_field:
            continue
        ys: List[Optional[float]] = []
        for sec in x_seconds:
            vals = bucket_values.get(sec, {}).get(field, [])
            if vals:
                ys.append(sum(vals) / len(vals))
            else:
                ys.append(None)
        field_series[field] = ys

    return x_seconds, field_series


def export_sync_ts_video(
    rows: List[ParsedRow],
    fields: List[str],
    out_dir: Path,
    video_name: str,
    sync_field: str,
    step_seconds: int,
    max_seconds: int,
    fps: int,
) -> Optional[Path]:
    try:
        import cv2
        import numpy as np
    except Exception:
        print("[WARN] video export skipped: cv2/numpy not available")
        return None

    x_seconds, field_series = build_sync_ts_series(
        rows=rows,
        fields=fields,
        sync_field=sync_field,
        step_seconds=step_seconds,
        max_seconds=max_seconds,
    )

    use_sync_axis = len(x_seconds) > 1
    x_axis_label = f"{sync_field} relative seconds"
    if not use_sync_axis:
        # Fallback when sync_ts is invalid/constant, keep full playback by index.
        print(f"[WARN] sync field '{sync_field}' is invalid or constant, fallback to index axis")
        x_seconds = list(range(len(rows)))
        field_series = {}
        for field in fields:
            if field == sync_field:
                continue
            ys: List[Optional[float]] = []
            for row in rows:
                ys.append(row.values.get(field))
            field_series[field] = ys
        x_axis_label = "time-ordered index"

    valid_fields = [f for f, ys in field_series.items() if any(v is not None for v in ys)]
    if not x_seconds or not valid_fields:
        print(f"[WARN] video export skipped: no usable data for sync field '{sync_field}'")
        return None

    cols = 2
    rows_subplot = (len(valid_fields) + cols - 1) // cols
    fig, axes = plt.subplots(rows_subplot, cols, figsize=(12, 3.6 * rows_subplot), dpi=120)
    try:
        axes_list: List[Any] = list(axes.flat)  # type: ignore[attr-defined]
    except Exception:
        axes_list = [axes]

    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / video_name
    temp_video_path = out_dir / f"{video_path.stem}.partial{video_path.suffix}"
    if temp_video_path.exists():
        temp_video_path.unlink()

    width, height = fig.canvas.get_width_height()
    fourcc = getattr(cv2, "VideoWriter_fourcc")
    writer = cv2.VideoWriter(
        str(temp_video_path),
        fourcc(*"mp4v"),
        float(fps),
        (int(width), int(height)),
    )

    if not writer.isOpened():
        plt.close(fig)
        print("[WARN] video export skipped: failed to open video writer")
        return None

    x_min = x_seconds[0]
    x_max = x_seconds[-1]
    if x_min == x_max:
        x_max = x_min + max(1, step_seconds)
    y_limits: Dict[str, Tuple[float, float]] = {}
    for field in valid_fields:
        ys = [v for v in field_series[field] if v is not None]
        y_min = min(ys)
        y_max = max(ys)
        if y_min == y_max:
            pad = abs(y_min) * 0.05 + 1.0
            y_min -= pad
            y_max += pad
        y_limits[field] = (y_min, y_max)

    frames_written = 0
    interrupted = False
    try:
        for frame_idx, current_sec in enumerate(x_seconds):
            if STOP_REQUESTED:
                interrupted = True
                break

            if max_seconds > 0:
                if use_sync_axis:
                    window_left = max(x_min, current_sec - max_seconds)
                else:
                    window_left = max(x_min, current_sec - max_seconds + 1)
            else:
                window_left = x_min

            window_right = current_sec
            if window_left == window_right:
                window_right = window_left + max(1, step_seconds)

            for ax_i, ax in enumerate(axes_list):
                ax.clear()
                if ax_i >= len(valid_fields):
                    ax.axis("off")
                    continue

                field = valid_fields[ax_i]
                xs_draw: List[int] = []
                ys_draw: List[float] = []
                for sec, val in zip(x_seconds, field_series[field]):
                    if sec > current_sec:
                        break
                    if sec < window_left:
                        continue
                    if val is not None:
                        xs_draw.append(sec)
                        ys_draw.append(val)

                if xs_draw:
                    ax.plot(xs_draw, ys_draw, linewidth=1.5)
                ax.set_title(field)
                ax.set_xlabel(x_axis_label)
                ax.set_ylabel(field)
                ax.set_xlim(window_left, window_right)
                y_min, y_max = y_limits[field]
                ax.set_ylim(y_min, y_max)
                ax.grid(True, linestyle="--", alpha=0.35)

            fig.suptitle(
                f"playback | x={current_sec}/{x_max} | frame={frame_idx + 1}/{len(x_seconds)} | window={max_seconds}",
                fontsize=11,
            )
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
            canvas = fig.canvas
            canvas.draw()
            if hasattr(canvas, "buffer_rgba"):
                rgba = np.asarray(getattr(canvas, "buffer_rgba")())
            else:
                rgb = np.frombuffer(getattr(canvas, "tostring_rgb")(), dtype=np.uint8)
                rgba = rgb.reshape((height, width, 3))
                rgba = cv2.cvtColor(rgba, cv2.COLOR_RGB2RGBA)
            bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            writer.write(bgr)
            frames_written += 1
    finally:
        writer.release()
        plt.close(fig)

    if frames_written == 0:
        if temp_video_path.exists():
            temp_video_path.unlink()
        print("[WARN] video export skipped: no frame written")
        return None

    if not interrupted and frames_written == len(x_seconds):
        os.replace(str(temp_video_path), str(video_path))
        return video_path

    partial_path = out_dir / f"{video_path.stem}_partial{video_path.suffix}"
    if partial_path.exists():
        partial_path.unlink()
    os.replace(str(temp_video_path), str(partial_path))
    print(f"[WARN] video interrupted, partial file saved: {partial_path}")
    return partial_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract spreader position log rows and plot fields.")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    parser.add_argument(
        "--keyword",
        default="fusion(pose) ok:",
        help="Text or pattern used to find target rows",
    )
    parser.add_argument(
        "--keyword-mode",
        choices=["literal", "regex", "wildcard"],
        default="literal",
        help="How --keyword is interpreted: literal/regex/wildcard",
    )
    parser.add_argument(
        "--fields",
        nargs="*",
        default=None,
        help="Field names to plot. Default: all parsed fields",
    )
    parser.add_argument(
        "--output-dir",
        default="./log_plot_output",
        help="Output directory for images and CSV",
    )
    parser.add_argument(
        "--csv-name",
        default="parsed_rows.csv",
        help="CSV file name written under output-dir",
    )
    parser.add_argument(
        "--export-video",
        action="store_true",
        help="Export a playback video using sync_ts as x-axis (optional)",
    )
    parser.add_argument(
        "--video-name",
        default="sync_ts_playback.mp4",
        help="Output video file name under output-dir",
    )
    parser.add_argument(
        "--video-sync-field",
        default="sync_ts",
        help="Field used as x-axis time source for video",
    )
    parser.add_argument(
        "--video-step-seconds",
        type=int,
        default=1,
        help="Video x-axis step in seconds",
    )
    parser.add_argument(
        "--video-max-seconds",
        type=int,
        default=60,
        help="Maximum playback range in seconds",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=10,
        help="Video frame rate",
    )
    return parser.parse_args()


def main() -> int:
    install_signal_handlers()
    args = parse_args()
    log_file = Path(args.log_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not log_file.exists():
        print(f"[ERROR] log file does not exist: {log_file}")
        return 1

    try:
        rows = extract_rows(log_file=log_file, keyword=args.keyword, mode=args.keyword_mode)
    except re.error as exc:
        print(f"[ERROR] invalid keyword regex/pattern: {exc}")
        return 4
    if not rows:
        print("[WARN] no matched rows found")
        return 2

    all_fields = collect_fields(rows)
    selected_fields = args.fields if args.fields else all_fields
    selected_fields = [f for f in selected_fields if f in all_fields]

    if not selected_fields:
        print("[WARN] no valid fields to plot")
        return 3

    csv_path = output_dir / args.csv_name

    write_csv(rows=rows, fields=selected_fields, csv_path=csv_path)
    image_paths = plot_each_field(rows=rows, fields=selected_fields, out_dir=output_dir)

    print(f"[OK] matched rows: {len(rows)}")
    print(f"[OK] keyword: {args.keyword} ({args.keyword_mode})")
    print(f"[OK] fields: {', '.join(selected_fields)}")
    print(f"[OK] csv: {csv_path}")
    print(f"[OK] images generated: {len(image_paths)}")
    for p in image_paths:
        print(f"  - {p}")

    if args.export_video:
        if args.video_step_seconds <= 0 or args.video_max_seconds <= 0 or args.video_fps <= 0:
            print("[WARN] video export skipped: step/max/fps must be > 0")
        else:
            video_path = export_sync_ts_video(
                rows=rows,
                fields=selected_fields,
                out_dir=output_dir,
                video_name=args.video_name,
                sync_field=args.video_sync_field,
                step_seconds=args.video_step_seconds,
                max_seconds=args.video_max_seconds,
                fps=args.video_fps,
            )
            if video_path is not None:
                print(f"[OK] video: {video_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# python3 spreader_position_log_plot.py \
#   --log-file /home/dnt/cpp_ws_ros2_rtg/node_logs/cpp_spreader_position_node/spreader_position_2026-04-09.log \
#   --keyword 'fusion(*) ok:' \
#   --keyword-mode wildcard \
#   --fields plc_h z x y theta zeta \
#   --output-dir ./my_output \
#   --csv-name my_parsed_rows.csv

# python3 spreader_position_log_plot.py \
#   --log-file /home/dnt/ws_ros2_rtg/src/rtg_device_debug_package/test/spreader_position_2026-04-09_04.log \
#   --keyword 'fusion(*) ok:' \
#   --keyword-mode wildcard \
#   --fields plc_h z x y theta zeta \
#   --output-dir ./my_output \
#   --csv-name my_parsed_rows.csv \
#   --export-video \
#   --video-sync-field sync_ts \
#   --video-step-seconds 1 \
#   --video-max-seconds 60 \
#   --video-fps 10

# --keyword 'fusion\([^)]*\) ok:'
# --keyword-mode regex