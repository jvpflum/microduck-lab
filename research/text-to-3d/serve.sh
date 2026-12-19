#!/bin/bash
# private ComfyUI on 127.0.0.1:8199 with a memory guard that only ever stops this server. Set COMFYUI_DIR and, if needed, COMFYUI_PYTHON
W=${WORK:-$PWD}; cd "${COMFYUI_DIR:-$HOME/ComfyUI}" || exit 1
mkdir -p "$W"/{out,in,tmp,user}
setsid nice -n 10 "${COMFYUI_PYTHON:-../venv/bin/python}" main.py --listen 127.0.0.1 --port 8199 --output-directory "$W/out" --input-directory "$W/in" --temp-directory "$W/tmp" --user-directory "$W/user" --database-url "sqlite:///$W/user/comfy.db" --disable-all-custom-nodes --disable-smart-memory --cache-none > "$W/server.log" 2>&1 &
P=$!; echo $P > "$W/server.pid"
MIN=999999
while kill -0 $P 2>/dev/null; do
  A=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ $A -lt $MIN ] && { MIN=$A; echo $MIN > "$W/min_available_mb"; }
  if [ $A -lt 8000 ]; then echo "GUARD: available ${A} MB, stopping own server $P" | tee -a "$W/server.log"; kill $P; fi
  sleep 1
done
echo "server ended" >> "$W/server.log"
