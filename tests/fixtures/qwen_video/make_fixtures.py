#!/usr/bin/env python3
"""Regenerate the small video-input fixtures with an ffmpeg executable.

Every frame is one solid color from COLORS (frame i uses COLORS[i]), so a
decoded frame identifies its presentation index. 64x48 pixels, 10 frames per
second, 20 frames. Outputs:
  solid_h264.mp4        H.264 (yuv420p) in MP4
  solid_vp9.webm        VP9 in WebM
  solid_audio.mp4       H.264 plus an AAC audio track (440 Hz sine)
  split_rotated.mp4     left half red, right half blue, stored 64x48, marked
                        for 90 degrees counterclockwise display rotation
Usage: make_fixtures.py OUTPUT_DIR
"""
import subprocess
import sys
from pathlib import Path

WIDTH, HEIGHT, FPS, FRAMES = 64, 48, 10, 20
COLORS = [((37 * i) % 256, (91 * i + 40) % 256, (173 * i + 200) % 256)
          for i in range(FRAMES)]


def ffmpeg(*args, data=None):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    *args], input=data, check=True)


def main():
    out = Path(sys.argv[1])
    solid = b"".join(bytes(c) * (WIDTH * HEIGHT) for c in COLORS)
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
           "-r", str(FPS), "-i", "pipe:0"]
    h264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "4",
            "-preset", "veryslow", "-g", "8", "-bf", "2"]
    ffmpeg(*raw, *h264, str(out / "solid_h264.mp4"), data=solid)
    ffmpeg(*raw, "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", "4",
           "-b:v", "0", "-g", "8", str(out / "solid_vp9.webm"), data=solid)
    ffmpeg(*raw, "-f", "lavfi", "-i",
           "sine=frequency=440:sample_rate=48000:duration=2",
           *h264, "-c:a", "aac", "-b:a", "64k", "-shortest",
           str(out / "solid_audio.mp4"), data=solid)
    row = bytes((255, 0, 0)) * (WIDTH // 2) + bytes((0, 0, 255)) * (WIDTH // 2)
    split = row * HEIGHT * 4
    tmp = out / "split_tmp.mp4"
    ffmpeg(*raw, *h264, str(tmp), data=split)
    ffmpeg("-display_rotation", "90", "-i", str(tmp), "-c", "copy",
           str(out / "split_rotated.mp4"))
    tmp.unlink()


if __name__ == "__main__":
    main()
