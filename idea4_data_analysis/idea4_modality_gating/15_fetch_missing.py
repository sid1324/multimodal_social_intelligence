"""
Step 15: download the Social-IQ 2.0 clips that download_all.py missed.

For every video in qa_train.json and qa_val.json that doesn't yet have both
video/<vid>.mp4 and audio/wav/<vid>.wav, this downloads the 60 s clip that starts at the
time in trims.json, then writes the mp4 and a mono 22.05 kHz wav (the same format
download_all.py makes). Files are written under a temporary name and renamed when complete,
so the scoring job never reads a half-written clip.

It pauses between videos, backs off when YouTube says "Too Many Requests", and records why
each failed video failed in fetch_log.csv. Rerun it any time: finished videos are skipped.

Usage (from the Social-IQ-2.0-Challenge folder, in the siq2b environment):
    python /work/hdd/bjuv/areddy4/siq2_gating/15_fetch_missing.py
"""

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError, download_range_func

SIQ2 = Path(os.environ.get("SIQ2_DIR", "/work/hdd/bjuv/areddy4/Social-IQ-2.0-Challenge/siq2"))
VIDEO_DIR = SIQ2 / "video"
WAV_DIR = SIQ2 / "audio" / "wav"
LOG = SIQ2 / "fetch_log.csv"
CLIP_SECONDS = 60
PAUSE = (4, 10)            # random pause between videos, in seconds
BACKOFF_MIN = [5, 15, 30]  # minutes to wait after 1st, 2nd, 3rd+ rate limit in a row


def start_time(v):
    """trims.json may store a number, a string, a list, or a dict; return the start second."""
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return float(v.split("-")[0])
    if isinstance(v, (list, tuple)):
        return float(v[0])
    if isinstance(v, dict):
        for k in ("start", "start_time", "trim_start", "s"):
            if k in v:
                return float(v[k])
        return float(next(iter(v.values())))
    raise ValueError(f"unknown trims.json entry: {v!r}")


def wanted_videos():
    vids = []
    for split in ["val", "train"]:
        with open(SIQ2 / "qa" / f"qa_{split}.json") as f:
            for line in f:
                line = line.strip()
                if line:
                    v = json.loads(line)["vid_name"]
                    if v not in vids:
                        vids.append(v)
    return vids


def have(vid):
    return (VIDEO_DIR / f"{vid}.mp4").exists() and (WAV_DIR / f"{vid}.wav").exists()


def fetch(vid, start, tmp):
    opts = {
        "format": "bv*[height<=480]+ba/b[height<=480]/b",
        "outtmpl": str(tmp / f"{vid}.%(ext)s"),
        "download_ranges": download_range_func(None, [(start, start + CLIP_SECONDS)]),
        "force_keyframes_at_cuts": True,
        "merge_output_format": "mp4",
        "sleep_interval_requests": 1,
        "retries": 3,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with YoutubeDL(opts) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={vid}"])
    mp4 = tmp / f"{vid}.mp4"
    if not mp4.exists():
        raise RuntimeError("no mp4 after download")
    wav = tmp / f"{vid}.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vn", "-ac", "1",
                    "-ar", "22050", "-acodec", "pcm_s16le", str(wav)], check=True)
    # rename into place only when both files are complete
    shutil.move(str(mp4), VIDEO_DIR / f"{vid}.mp4.part_tmp")
    shutil.move(str(wav), WAV_DIR / f"{vid}.wav.part_tmp")
    os.replace(VIDEO_DIR / f"{vid}.mp4.part_tmp", VIDEO_DIR / f"{vid}.mp4")
    os.replace(WAV_DIR / f"{vid}.wav.part_tmp", WAV_DIR / f"{vid}.wav")


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    with open(SIQ2 / "trims.json") as f:
        trims = json.load(f)
    vids = wanted_videos()
    todo = [v for v in vids if not have(v)]
    print(f"{len(vids)} videos in train+val; {len(vids) - len(todo)} already done; {len(todo)} to fetch",
          flush=True)

    new_log = not LOG.exists()
    log = open(LOG, "a", newline="")
    w = csv.writer(log)
    if new_log:
        w.writerow(["time", "vid", "status", "detail"])

    ok = fail = 0
    rate_limited_in_a_row = 0
    for i, vid in enumerate(todo, 1):
        if vid not in trims:
            w.writerow([time.strftime("%H:%M:%S"), vid, "skip", "no entry in trims.json"])
            fail += 1
            continue
        start = start_time(trims[vid])
        for attempt in range(2):
            try:
                with tempfile.TemporaryDirectory(dir=SIQ2) as t:
                    fetch(vid, start, Path(t))
                w.writerow([time.strftime("%H:%M:%S"), vid, "ok", ""])
                ok += 1
                rate_limited_in_a_row = 0
                break
            except (DownloadError, RuntimeError, subprocess.CalledProcessError) as e:
                msg = str(e).replace("\n", " ")[:300]
                if "429" in msg or "Too Many Requests" in msg or "not a bot" in msg:
                    rate_limited_in_a_row += 1
                    wait = BACKOFF_MIN[min(rate_limited_in_a_row, len(BACKOFF_MIN)) - 1]
                    print(f"  rate limited on {vid}; waiting {wait} min", flush=True)
                    w.writerow([time.strftime("%H:%M:%S"), vid, "rate_limited", msg])
                    log.flush()
                    time.sleep(wait * 60)
                    continue           # retry this video once after the wait
                w.writerow([time.strftime("%H:%M:%S"), vid, "fail", msg])
                fail += 1
                break
        else:
            fail += 1
        log.flush()
        print(f"[{i}/{len(todo)}] {vid}: ok {ok}, failed {fail}", flush=True)
        time.sleep(random.uniform(*PAUSE))

    log.close()
    print(f"\nDone. New clips: {ok}. Failed: {fail}. Reasons are in {LOG}")
    print(f"Clips now on disk: {sum(1 for v in vids if have(v))} of {len(vids)}")


if __name__ == "__main__":
    sys.exit(main())
