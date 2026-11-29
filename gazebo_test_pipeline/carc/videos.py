"""Render every recorded mission, then archive its MP4s by the mission score.

Rendering runs inside the ROS container; archive() is also used by the host
driver, so the requested scratch destination need not be mounted in the SIF.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from campaign import sha256, write_json

VIEWS = ("overview", "top")


def has_telemetry(summary_path):
    run = Path(summary_path).parent
    summary = json.loads(Path(summary_path).read_text())
    if summary.get("schema", "").startswith("ares-gz-swarm"):
        manifest = run / "manifest.json"
        if not manifest.is_file():
            return False
        controls = [run / "drones" / d["id"] / "control.csv" for d in json.loads(manifest.read_text()).get("drones", [])]
    else:
        controls = [run / "control.csv"]
    return bool(controls) and all(path.is_file() for path in controls)


def valid_mp4(path):
    if not path.is_file() or not path.stat().st_size:
        return False
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name", "-of", "json", str(path)], capture_output=True, text=True)
    return probe.returncode == 0 and bool(json.loads(probe.stdout).get("streams"))


def render_all(root):
    root = Path(root)
    entries = []
    unavailable = []
    renderable = 0
    summaries = sorted(root.rglob("summary.json"))
    if not summaries:
        raise RuntimeError("No experiment summaries to render")
    for summary_path in summaries:
        summary = json.loads(summary_path.read_text())
        if "mission_success" not in summary:
            continue
        if not has_telemetry(summary_path):
            unavailable.append(dict(summary=str(summary_path), reason="No recorded flight telemetry"))
            write_json(root / "video_unavailable.json", unavailable)
            continue
        renderable += 1
        run = summary_path.parent
        try:
            if not all(valid_mp4(run / f"replay_{view}.mp4") for view in VIEWS):
                if summary.get("schema", "").startswith("ares-gz-swarm"):
                    from ares_gz.swarm.replay_swarm import render_swarm_replay
                    render_swarm_replay(run, views=list(VIEWS))
                else:
                    from ares_gz.replay import render_replay
                    render_replay(run, views=list(VIEWS))
        finally:
            # Retain/export any finished view even if another view was interrupted.
            for view in VIEWS:
                video = run / f"replay_{view}.mp4"
                if valid_mp4(video):
                    entries.append(dict(path=str(video), sha256=sha256(video), summary=str(summary_path), view=view))
            write_json(root / "video_results.json", entries)
    expected = 2 * renderable
    if expected == 0 or len(entries) != expected:
        raise RuntimeError(f"Only {len(entries)}/{expected} validated MP4s rendered")


def archive(root, destination, configuration):
    root, destination = Path(root), Path(destination)
    report = root / "video_results.json"
    if not report.exists():
        return []
    outputs = []
    for record in json.loads(report.read_text()):
        video, summary_path = Path(record["path"]), Path(record["summary"])
        if not video.resolve().is_relative_to(root.resolve()) or not summary_path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Video index refers outside this attempt's results")
        summary = json.loads(summary_path.read_text())
        if not isinstance(summary.get("mission_success"), bool):
            raise ValueError("A video requires an explicit mission pass/fail score")
        if sha256(video) != record["sha256"]:
            raise ValueError(f"Video checksum mismatch: {video}")
        folder = destination / ("PASSED" if summary["mission_success"] else "FAILED")
        folder.mkdir(parents=True, exist_ok=True)
        label = "_".join(str(v) for v in [configuration, summary["scenario"], summary.get("start_id", "swarm"),
                                        "seed" + str(summary["seed"]), summary["run_id"], record["view"]])
        label = re.sub(r"[^A-Za-z0-9_.-]", "-", label)
        target = folder / (label + ".mp4")
        if target.exists() and sha256(target) != record["sha256"]:
            target = folder / (label + "_" + uuid.uuid4().hex[:8] + ".mp4")
        if not target.exists():
            partial = folder / ("." + target.name + "." + uuid.uuid4().hex[:8] + ".partial")
            shutil.copy2(video, partial)
            if sha256(partial) != record["sha256"]:
                raise ValueError("Archived video differs from source")
            partial.replace(target)
        outputs.append(dict(source=str(video), destination=str(target), sha256=record["sha256"],
                            mission_success=summary["mission_success"]))
    write_json(root / "video_archive.json", outputs)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    from ares_gz.batch_signals import install_batch_signals
    install_batch_signals()
    render_all(args.results)
