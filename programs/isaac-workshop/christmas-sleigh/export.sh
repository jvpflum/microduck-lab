#!/bin/sh
# Makes the copies to share from the finished 4K card. usage: export.sh master.mp4 [linkedin 4k 1080p]
# Optional: LIMIT=3 exports only the first three seconds, to try it out.
set -e; M=$1; [ -f "$M" ] || { echo "usage: export.sh master.mp4 [linkedin 4k 1080p]"; exit 2; }; shift; [ $# -gt 0 ] || set -- linkedin 4k 1080p
B=${M%.mp4}; T=${LIMIT:+-t $LIMIT}; C="-pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709"
for k in "$@"; do O=$B-$k.mp4; case $k in
  linkedin)   # LinkedIn lists a 30 Mbit/s limit, so stay under it: 1080p H.264 in two passes at 25
    P="-vf scale=1920:1080:flags=lanczos -c:v libx264 -profile:v high -preset slow -b:v 25M -maxrate 28M -bufsize 28M -g 50 $C -passlogfile $B.pass"
    ffmpeg -v error -y -i "$M" $T $P -pass 1 -an -f mp4 /dev/null
    ffmpeg -v error -y -i "$M" $T $P -pass 2 -c:a aac -b:a 256k -ar 48000 -movflags +faststart "$O"; rm -f "$B".pass-*;;
  4k)         # HEVC for phones, TVs and Safari. hevc_videotoolbox is a Mac encoder; use libx265 -crf 18 elsewhere
    ffmpeg -v error -y -i "$M" $T -c:v "${HEVC:-hevc_videotoolbox}" -b:v 32M -maxrate 45M -tag:v hvc1 $C -c:a copy -movflags +faststart "$O";;
  1080p)      ffmpeg -v error -y -i "$M" $T -vf scale=1920:1080:flags=lanczos -c:v libx264 -preset slow -crf 21 $C -c:a copy -movflags +faststart "$O";;
  *) echo "unknown copy: $k"; exit 2;; esac
  ffprobe -v error -select_streams v -show_entries stream=codec_name,width,height,nb_frames,bit_rate -of csv=p=0 "$O"; done
