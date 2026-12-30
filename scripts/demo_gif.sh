#!/usr/bin/env bash
# Cut site/demo.mp4 into assets/demo.gif, the clip at the top of the README.
#
# The first two beats only: the loop being built (sped up most), then the
# filter sweep. The third, a fader moved by hand, needs the full video to make
# sense. Times are seconds in the current demo.mp4; if it is refilmed, read them
# off the new footage. The crop drops slivers of desktop around Live's window.
set -euo pipefail
cd "$(dirname "$0")/.."

ffmpeg -nostdin -y -v error -i site/demo.mp4 -filter_complex "\
[0:v]crop=1904:1180:0:5,split=3[i][j][k];\
[i]trim=0.3:4.3,setpts=(PTS-STARTPTS)/1.6[a];\
[j]trim=4.3:28.3,setpts=(PTS-STARTPTS)/5[b];\
[k]trim=28.3:42.4,setpts=(PTS-STARTPTS)/2[c];\
[a][b][c]concat=n=3:v=1,fps=10,scale=1200:-1:flags=lanczos,tpad=stop_mode=clone:stop_duration=1.5,split[x][y];\
[x]palettegen=max_colors=255:stats_mode=full[p];[y][p]paletteuse=dither=none:diff_mode=rectangle" assets/demo.gif
ls -lh assets/demo.gif
