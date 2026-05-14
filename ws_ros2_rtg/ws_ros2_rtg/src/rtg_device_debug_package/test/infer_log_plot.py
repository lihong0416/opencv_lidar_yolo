#!/usr/bin/env python3
"""Parse inference logs and generate hourly analysis charts by model id.

Expected log format example:
  [2026-04-10 00:00:00][...][...][...][error] SchedulerWorker: Model 5 Processing time: 100.21 ms
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


LINE_RE = re.compile(
	r"\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*?"
	r"SchedulerWorker:\s*Model\s+(?P<model_id>\d+)\s+Processing time:\s*"
	r"(?P<latency>[-+]?\d+(?:\.\d+)?)\s*ms",
)


@dataclass
class InferRow:
	ts: datetime
	model_id: int
	latency_ms: float


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Analyze inference log: hourly count and hourly avg latency by model id",
	)
	parser.add_argument("--log-file", required=True, help="Path to log file")
	parser.add_argument(
		"--output-dir",
		default="./infer_log_plot_output",
		help="Directory for output images and CSV files",
	)
	parser.add_argument(
		"--csv-name",
		default="infer_parsed_rows.csv",
		help="CSV filename for parsed rows under output-dir",
	)
	parser.add_argument(
		"--summary-csv-name",
		default="infer_hourly_summary.csv",
		help="CSV filename for hourly grouped summary under output-dir",
	)
	return parser.parse_args()


def parse_rows(log_file: Path) -> List[InferRow]:
	rows: List[InferRow] = []
	with log_file.open("r", encoding="utf-8", errors="ignore") as f:
		for line in f:
			m = LINE_RE.search(line)
			if not m:
				continue
			try:
				ts = datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S")
				model_id = int(m.group("model_id"))
				latency_ms = float(m.group("latency"))
			except ValueError:
				continue
			rows.append(InferRow(ts=ts, model_id=model_id, latency_ms=latency_ms))

	rows.sort(key=lambda r: r.ts)
	return rows


def group_hourly(rows: List[InferRow]) -> Dict[Tuple[datetime, int], Dict[str, float]]:
	grouped: Dict[Tuple[datetime, int], Dict[str, float]] = {}
	for row in rows:
		hour_ts = row.ts.replace(minute=0, second=0, microsecond=0)
		key = (hour_ts, row.model_id)
		if key not in grouped:
			grouped[key] = {"count": 0.0, "sum_latency": 0.0}
		grouped[key]["count"] += 1.0
		grouped[key]["sum_latency"] += row.latency_ms
	return grouped


def write_parsed_csv(rows: List[InferRow], csv_path: Path) -> None:
	csv_path.parent.mkdir(parents=True, exist_ok=True)
	with csv_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["timestamp", "model_id", "latency_ms"])
		for row in rows:
			writer.writerow([
				row.ts.strftime("%Y-%m-%d %H:%M:%S"),
				row.model_id,
				f"{row.latency_ms:.6f}",
			])


def write_summary_csv(
	grouped: Dict[Tuple[datetime, int], Dict[str, float]],
	summary_csv_path: Path,
) -> None:
	summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
	with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["hour", "model_id", "count", "avg_latency_ms"])
		for (hour_ts, model_id) in sorted(grouped.keys()):
			count = int(grouped[(hour_ts, model_id)]["count"])
			sum_latency = grouped[(hour_ts, model_id)]["sum_latency"]
			avg = (sum_latency / count) if count > 0 else 0.0
			writer.writerow([
				hour_ts.strftime("%Y-%m-%d %H:%M:%S"),
				model_id,
				count,
				f"{avg:.6f}",
			])


def build_series(
	grouped: Dict[Tuple[datetime, int], Dict[str, float]],
) -> Tuple[List[datetime], List[int], Dict[int, List[int]], Dict[int, List[Optional[float]]]]:
	hours = sorted({hour for (hour, _) in grouped.keys()})
	models = sorted({model_id for (_, model_id) in grouped.keys()})

	count_series: Dict[int, List[int]] = {model_id: [] for model_id in models}
	avg_series: Dict[int, List[Optional[float]]] = {model_id: [] for model_id in models}

	for hour in hours:
		for model_id in models:
			stat = grouped.get((hour, model_id))
			if stat is None:
				count_series[model_id].append(0)
				avg_series[model_id].append(None)
				continue

			count = int(stat["count"])
			sum_latency = stat["sum_latency"]
			avg = (sum_latency / count) if count > 0 else None
			count_series[model_id].append(count)
			avg_series[model_id].append(avg)

	return hours, models, count_series, avg_series


def floor_datetime(dt: datetime, minutes: int) -> datetime:
	total_minutes = dt.hour * 60 + dt.minute
	bucket_minutes = (total_minutes // minutes) * minutes
	return dt.replace(
		hour=bucket_minutes // 60,
		minute=bucket_minutes % 60,
		second=0,
		microsecond=0,
	)


def group_by_minutes(rows: List[InferRow], minutes: int) -> Dict[Tuple[datetime, int], Dict[str, float]]:
	grouped: Dict[Tuple[datetime, int], Dict[str, float]] = {}
	for row in rows:
		bucket_ts = floor_datetime(row.ts, minutes)
		key = (bucket_ts, row.model_id)
		if key not in grouped:
			grouped[key] = {"count": 0.0, "sum_latency": 0.0}
		grouped[key]["count"] += 1.0
		grouped[key]["sum_latency"] += row.latency_ms
	return grouped


def build_model_series_5m(
	grouped_5m: Dict[Tuple[datetime, int], Dict[str, float]],
	minutes: int,
) -> Tuple[List[int], Dict[int, List[datetime]], Dict[int, List[int]], Dict[int, List[Optional[float]]]]:
	models = sorted({model_id for (_, model_id) in grouped_5m.keys()})

	times_by_model: Dict[int, List[datetime]] = {}
	counts_by_model: Dict[int, List[int]] = {}
	avg_by_model: Dict[int, List[Optional[float]]] = {}

	for model_id in models:
		model_times = sorted({ts for (ts, mid) in grouped_5m.keys() if mid == model_id})
		if not model_times:
			continue

		start = model_times[0]
		end = model_times[-1]
		full_times: List[datetime] = []
		cur = start
		step = timedelta(minutes=minutes)
		while cur <= end:
			full_times.append(cur)
			cur += step

		times_by_model[model_id] = full_times
		counts_by_model[model_id] = []
		avg_by_model[model_id] = []

		for ts in full_times:
			stat = grouped_5m.get((ts, model_id))
			if stat is None:
				counts_by_model[model_id].append(0)
				avg_by_model[model_id].append(None)
				continue

			count = int(stat["count"])
			sum_latency = stat["sum_latency"]
			counts_by_model[model_id].append(count)
			avg_by_model[model_id].append((sum_latency / count) if count > 0 else None)

	return models, times_by_model, counts_by_model, avg_by_model


def plot_model_individual_5m(
	model_id: int,
	times: List[datetime],
	counts: List[int],
	avg_latencies: List[Optional[float]],
	out_file: Path,
	minutes: int,
) -> None:
	fig, axes = plt.subplots(2, 1, figsize=(12, 7), dpi=120, sharex=True)

	ax_count = axes[0]
	ax_count.plot(times, counts, marker="o", linewidth=1.4, color="#1f77b4")
	ax_count.set_title(f"Model {model_id} | {minutes}-Minute Bucket Count")
	ax_count.set_ylabel("Count")
	ax_count.grid(True, linestyle="--", alpha=0.35)

	ax_avg = axes[1]
	ax_avg.plot(times, avg_latencies, marker="o", linewidth=1.4, color="#ff7f0e")
	ax_avg.set_title(f"Model {model_id} | {minutes}-Minute Bucket Average Latency")
	ax_avg.set_ylabel("Average Latency (ms)")
	ax_avg.set_xlabel("Time")
	ax_avg.grid(True, linestyle="--", alpha=0.35)
	ax_avg.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))

	fig.autofmt_xdate(rotation=25)
	fig.tight_layout()
	out_file.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(str(out_file))
	plt.close(fig)


def plot_hourly_count(hours: List[datetime], models: List[int], count_series: Dict[int, List[int]], out_file: Path) -> None:
	fig = plt.figure(figsize=(12, 5), dpi=120)
	ax = fig.add_subplot(111)

	for model_id in models:
		ax.plot(hours, count_series[model_id], marker="o", linewidth=1.4, label=f"Model {model_id}")

	ax.set_title("Hourly Inference Count by Model")
	ax.set_xlabel("Hour")
	ax.set_ylabel("Count")
	ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
	fig.autofmt_xdate(rotation=25)
	ax.grid(True, linestyle="--", alpha=0.35)
	ax.legend(fontsize=8, ncol=2)
	fig.tight_layout()
	out_file.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(str(out_file))
	plt.close(fig)


def plot_hourly_avg_latency(
	hours: List[datetime],
	models: List[int],
	avg_series: Dict[int, List[Optional[float]]],
	out_file: Path,
) -> None:
	fig = plt.figure(figsize=(12, 5), dpi=120)
	ax = fig.add_subplot(111)

	for model_id in models:
		ax.plot(hours, avg_series[model_id], marker="o", linewidth=1.4, label=f"Model {model_id}")

	ax.set_title("Hourly Average Processing Time by Model")
	ax.set_xlabel("Hour")
	ax.set_ylabel("Average Latency (ms)")
	ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
	fig.autofmt_xdate(rotation=25)
	ax.grid(True, linestyle="--", alpha=0.35)
	ax.legend(fontsize=8, ncol=2)
	fig.tight_layout()
	out_file.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(str(out_file))
	plt.close(fig)


def main() -> int:
	args = parse_args()
	log_file = Path(args.log_file)
	out_dir = Path(args.output_dir)

	if not log_file.exists():
		print(f"[ERROR] log file does not exist: {log_file}")
		return 1

	rows = parse_rows(log_file)
	if not rows:
		print("[WARN] no matching inference rows found")
		return 2

	grouped = group_hourly(rows)
	hours, models, count_series, avg_series = build_series(grouped)
	if not hours or not models:
		print("[WARN] no hourly grouped data after parsing")
		return 3

	parsed_csv_path = out_dir / args.csv_name
	summary_csv_path = out_dir / args.summary_csv_name
	count_plot_path = out_dir / "model_hourly_count.png"
	avg_plot_path = out_dir / "model_hourly_avg_latency_ms.png"

	write_parsed_csv(rows, parsed_csv_path)
	write_summary_csv(grouped, summary_csv_path)
	plot_hourly_count(hours, models, count_series, count_plot_path)
	plot_hourly_avg_latency(hours, models, avg_series, avg_plot_path)

	grouped_5m = group_by_minutes(rows, minutes=5)
	models_5m, times_by_model, counts_by_model, avg_by_model = build_model_series_5m(grouped_5m, minutes=5)
	model_plot_paths: List[Path] = []
	for model_id in models_5m:
		plot_path = out_dir / f"model_{model_id}_5min_detail.png"
		plot_model_individual_5m(
			model_id=model_id,
			times=times_by_model[model_id],
			counts=counts_by_model[model_id],
			avg_latencies=avg_by_model[model_id],
			out_file=plot_path,
			minutes=5,
		)
		model_plot_paths.append(plot_path)

	print(f"[OK] parsed rows: {len(rows)}")
	print(f"[OK] model ids: {', '.join(str(m) for m in models)}")
	print(f"[OK] parsed csv: {parsed_csv_path}")
	print(f"[OK] summary csv: {summary_csv_path}")
	print(f"[OK] hourly count plot: {count_plot_path}")
	print(f"[OK] hourly average latency plot: {avg_plot_path}")
	print(f"[OK] model 5-minute detail plots: {len(model_plot_paths)}")
	for p in model_plot_paths:
		print(f"  - {p}")

	return 0


if __name__ == "__main__":
	raise SystemExit(main())


# Example:
# python3 infer_log_plot.py \
#   --log-file /home/dnt/ws_ros2_rtg/src/rtg_device_debug_package/test/655_stream_center_2026-04-10.log \
#   --output-dir ./infer_output
