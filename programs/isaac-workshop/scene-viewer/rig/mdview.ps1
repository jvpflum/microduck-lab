# Start, stop or check the scene viewer on the render rig. Run over SSH from the Mac launcher, or by hand.
#   powershell -ExecutionPolicy Bypass -File mdview.ps1 start [-Scene xmas] [-PublicIp 100.x.y.z]
#   powershell -ExecutionPolicy Bypass -File mdview.ps1 stop | status | gpu
# The app runs as a scheduled task in the signed-in user's session so it outlives the SSH connection.
param(
    [Parameter(Position = 0)][ValidateSet('start', 'stop', 'status', 'gpu', 'hub-install', 'hub-restart', 'hub-stop', 'hub-status')][string]$Action = 'status',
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
        # the viewer exits by itself, and Windows reuses PIDs: only ever match (and stop) our own process
        $id = [int](Get-Content $PidFile)
        $c = Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue
        if ($c -and $c.CommandLine -like '*viewer_app.py*') { return Get-Process -Id $id -ErrorAction SilentlyContinue }
    }
    # one the project hub started: it has no PID file
    $c = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*viewer_app.py*' } | Select-Object -First 1
    if ($c) { return Get-Process -Id $c.ProcessId -ErrorAction SilentlyContinue }
    return $null
}

switch ($Action) {
    'hub-install' {
        # The project hub: GPU-free, always on, started at sign-in in the user's session (so the viewer it starts can
        # use the GPU and the display like any desktop app).
        $HubCmd = Join-Path $Work 'hub.cmd'
        @(
            '@echo off',
            "cd /d `"$Here`"",
            "`"$Python`" -u `"$Here\hub.py`" --config `"$Here\scenes.json`" > `"$Work\hub.log`" 2>&1"
        ) | Set-Content -Encoding ASCII $HubCmd
        # no console window to close by accident, and no 3-day limit (the default for scheduled tasks)
        $me = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        Register-ScheduledTask -Force -TaskName MicroduckProjectHub `
            -Action (New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\conhost.exe" -Argument "--headless cmd.exe /c `"$HubCmd`"") `
            -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $me) `
            -Principal (New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited) `
            -Settings (New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries) | Out-Null
        cmd /c "schtasks /Run /TN MicroduckProjectHub >nul 2>&1"
        Start-Sleep 3
        Get-Content (Join-Path $Work 'hub.log') -Tail 5
    }
    'hub-restart' {
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*hub.py*' } |
            ForEach-Object { cmd /c "taskkill /T /F /PID $($_.ProcessId) >nul 2>&1" }
        cmd /c "schtasks /Run /TN MicroduckProjectHub >nul 2>&1"
        Start-Sleep 3
        Get-Content (Join-Path $Work 'hub.log') -Tail 5
    }
    'hub-stop' {
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*hub.py*' } |
            ForEach-Object { cmd /c "taskkill /T /F /PID $($_.ProcessId) >nul 2>&1"; "stopped hub pid $($_.ProcessId)" }
    }
    'hub-status' {
        $h = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*hub.py*' }
        if ($h) { "hub running pid $(@($h)[0].ProcessId)" } else { 'hub stopped' }
        $l = Join-Path $Work 'hub.log'; if (Test-Path $l) { Get-Content $l -Tail 10 }
    }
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
        if ($p) {
            # the venv's python.exe is only a launcher: end its whole tree, then wait so the log and ports are free again
            $ids = @($p.Id) + @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | ForEach-Object { $_.ProcessId })
            cmd /c "taskkill /T /F /PID $($p.Id) >nul 2>&1"
            Wait-Process -Id $ids -Timeout 20 -ErrorAction SilentlyContinue
            'stopped'
        } else { 'not running' }
        Remove-Item $PidFile -ErrorAction SilentlyContinue
        cmd /c "schtasks /End /TN $Task >nul 2>&1 & schtasks /Delete /F /TN $Task >nul 2>&1"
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
        cmd /c "schtasks /Create /F /TN $Task /SC ONCE /ST 00:00 /RL LIMITED /IT /TR `"$Cmd`" >nul 2>&1"
        cmd /c "schtasks /Run /TN $Task >nul 2>&1"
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
