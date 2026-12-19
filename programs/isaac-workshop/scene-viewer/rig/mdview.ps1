# Start, stop or check the scene viewer on the render rig. Run over SSH from the Mac launcher, or by hand.
#   powershell -ExecutionPolicy Bypass -File mdview.ps1 start [-Scene xmas] [-PublicIp 100.x.y.z]
#   powershell -ExecutionPolicy Bypass -File mdview.ps1 stop | status | gpu
# The app runs as a scheduled task in the signed-in user's session so it outlives the SSH connection.
param(
    [Parameter(Position = 0)][ValidateSet('start', 'stop', 'status', 'gpu')][string]$Action = 'status',
    [string]$Scene = '',
    [string]$PublicIp = '',
    [string]$Python = $(if ($env:MDVIEW_PY) { $env:MDVIEW_PY } else { "$env:USERPROFILE\Bramble4\ov\Scripts\python.exe" })
)
$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Work = Join-Path $env:USERPROFILE 'mdview'
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$Log = Join-Path $Work 'viewer.log'
$PidFile = Join-Path $Work 'viewer.pid'
$Task = 'MicroduckSceneViewer'

function Get-Viewer {
    if (Test-Path $PidFile) {
        $p = Get-Process -Id ([int](Get-Content $PidFile)) -ErrorAction SilentlyContinue
        if ($p) { return $p }
    }
    return $null
}

switch ($Action) {
    'gpu' {
        & nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
        & nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
    }
    'status' {
        $p = Get-Viewer
        if ($p) { "running pid $($p.Id)" } else { 'stopped' }
        if (Test-Path $Log) { Get-Content $Log -Tail 15 }
    }
    'stop' {
        $p = Get-Viewer
        if ($p) { Stop-Process -Id $p.Id -Force; 'stopped' } else { 'not running' }
        Remove-Item $PidFile -ErrorAction SilentlyContinue
        schtasks /End /TN $Task 2>$null | Out-Null
    }
    'start' {
        if (Get-Viewer) { 'already running'; break }
        $argsList = @("`"$Here\viewer_app.py`"", '--config', "`"$Here\scenes.json`"")
        if ($Scene) { $argsList += @('--scene', $Scene) }
        if ($PublicIp) { $argsList += @('--public-ip', $PublicIp) }
        # a tiny wrapper records the PID and the log, so 'stop' and 'status' can find it later
        $Cmd = Join-Path $Work 'run.cmd'
        @(
            '@echo off',
            'set OMNI_KIT_ACCEPT_EULA=YES',
            "cd /d `"$Here`"",
            "`"$Python`" -u $($argsList -join ' ') > `"$Log`" 2>&1"
        ) | Set-Content -Encoding ASCII $Cmd
        Remove-Item $Log -ErrorAction SilentlyContinue
        schtasks /Create /F /TN $Task /SC ONCE /ST 00:00 /RL LIMITED /IT /TR "`"$Cmd`"" | Out-Null
        schtasks /Run /TN $Task | Out-Null
        $deadline = (Get-Date).AddSeconds(20)
        do {
            Start-Sleep -Milliseconds 500
            $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
                Where-Object { $_.CommandLine -like '*viewer_app.py*' } | Select-Object -First 1
        } until ($p -or (Get-Date) -gt $deadline)
        if (-not $p) { 'failed to start'; if (Test-Path $Log) { Get-Content $Log -Tail 30 }; exit 1 }
        Set-Content $PidFile $p.ProcessId
        "started pid $($p.ProcessId)"
    }
}
