#!/usr/bin/env bash
# Turn a screen recording into the README demo GIF.
#   tools/make_demo_gif.sh ~/Videos/Screencasts/Screencast*.webm [start_s] [length_s]
# Record with GNOME's built-in recorder (Ctrl+Shift+Alt+R starts and stops it) while
# `gesture-control run --small-preview` shows the camera in a small window.
set -euo pipefail
in="${1:?usage: $0 recording.webm [start_s] [length_s]}"
start="${2:-0}"
len="${3:-12}"
out="docs/demo.gif"
mkdir -p docs
ffmpeg -v error -y -ss "$start" -t "$len" -i "$in" \
  -vf "fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
  "$out"
ls -lh "$out"
