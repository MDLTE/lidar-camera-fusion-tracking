#!/bin/bash
# Turn the frames saved by "run_sequence --frames" into a GIF.
# Usage: tools/make_gif.sh FRAMES_DIR FIRST_FRAME COUNT OUTPUT.gif [width]
set -euo pipefail
ffmpeg -v error -y -framerate 10 -start_number "$2" -i "$1/%06d.jpg" -frames:v "$3" \
  -filter_complex "scale=${5:-800}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" \
  "$4"
ls -lh "$4"
