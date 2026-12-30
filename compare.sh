#!/usr/bin/env bash
set -euo pipefail
a=$1
b=$2
output=$3
mkdir "$output"
output=$(realpath "$output")
for label in a b; do
    file=${!label}
    ffprobe -v error -show_streams -show_frames -show_entries \
        stream=width,height,pix_fmt,avg_frame_rate:frame=best_effort_timestamp_time \
        -select_streams v:0 -of json "$file" > "$output/$label.video.json"
    ffmpeg -v error -xerror -i "$file" -map 0:v:0 -f framemd5 "$output/$label.video.md5"
    ffmpeg -v error -xerror -i "$file" -map 0:a:0 -c:a pcm_s16le -f hash -hash sha256 "$output/$label.audio.sha256"
done
cmp "$output/a.video.json" "$output/b.video.json"
test "$(grep -vc "^#" "$output/a.video.md5")" = 721
    ffmpeg -hide_banner -v info -xerror -i "$a" -i "$b" \
      -filter_complex "[0:v]settb=AVTB,setpts=PTS-STARTPTS[a];[1:v]settb=AVTB,setpts=PTS-STARTPTS[b];[a][b]psnr=stats_file=$output/psnr.frames.log:shortest=1:repeatlast=0" \
      -an -f null - 2>"$output/psnr.log"
    ffmpeg -hide_banner -v info -xerror -i "$a" -i "$b" \
      -filter_complex "[0:v]settb=AVTB,setpts=PTS-STARTPTS[a];[1:v]settb=AVTB,setpts=PTS-STARTPTS[b];[a][b]ssim=stats_file=$output/ssim.frames.log:shortest=1:repeatlast=0" \
      -an -f null - 2>"$output/ssim.log"

for metric in psnr ssim; do
    test "$(wc -l < "$output/$metric.frames.log")" = 721
    tail -1 "$output/$metric.log"
done
if cmp -s "$output/a.video.md5" "$output/b.video.md5"; then echo VIDEO_EQUAL; else echo VIDEO_DIFF; fi
if cmp -s "$output/a.audio.sha256" "$output/b.audio.sha256"; then echo PCM_EQUAL; else echo PCM_DIFF; fi
