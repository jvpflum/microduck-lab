# Opens the packaged game in a real window, posts key presses to that window only, and checks that Esc closes it.
# Must run in the signed-in desktop session, for example from a scheduled task created with schtasks /it.
param([string]$Root='C:\Projects\MicroduckSleigh',[string]$Exe="$Root\Builds\Stage\Windows\MicroduckSleigh.exe")
$T="$Root\Tests\window"; $U=$T.Replace('\','/'); New-Item -ItemType Directory -Force $T | Out-Null; Start-Transcript "$T\window.txt" -Force
Add-Type @"
using System;using System.Runtime.InteropServices;
public class K{[DllImport("user32.dll")]public static extern void keybd_event(byte v,byte s,uint f,UIntPtr e);[DllImport("user32.dll")]public static extern uint MapVirtualKey(uint c,uint t);[DllImport("user32.dll")]public static extern bool SetForegroundWindow(IntPtr h);[DllImport("user32.dll")]public static extern IntPtr GetForegroundWindow();[DllImport("user32.dll")]public static extern bool PostMessage(IntPtr h,uint m,IntPtr w,IntPtr l);[DllImport("user32.dll")]public static extern bool ShowWindow(IntPtr h,int c);[DllImport("user32.dll")]public static extern uint GetWindowThreadProcessId(IntPtr h,out uint p);}
"@
function Dn($v){[K]::PostMessage($g.MainWindowHandle,0x100,[IntPtr]$v,[IntPtr](1 -bor ([int64][K]::MapVirtualKey($v,0) -shl 16)))|Out-Null}; function Up($v){[K]::PostMessage($g.MainWindowHandle,0x101,[IntPtr]$v,[IntPtr](0xC0000001L -bor ([int64][K]::MapVirtualKey($v,0) -shl 16)))|Out-Null}; function Tap($v){Dn $v;Start-Sleep -m 90;Up $v}
$p=Start-Process $Exe -ArgumentList "-shots=6,15,19,22,24,27 -shotdir=$U -abslog=$U/game.log" -PassThru
$g=$null; foreach($i in 1..80){Start-Sleep -m 500; $g=Get-Process MicroduckSleigh -EA 0|?{$_.MainWindowHandle -ne 0 -and $_.Path -like '*Binaries*'}|select -First 1; if($g){break}}; if(!$g){'no window';Stop-Transcript;exit 1}
foreach($i in 1..80){if(Select-String -Quiet 'SLEIGH graphics' "$T\game.log"){break};Start-Sleep -m 250}; Start-Sleep 7
$q=0; [K]::GetWindowThreadProcessId([K]::GetForegroundWindow(),[ref]$q)|Out-Null; "in front before: $((Get-Process -Id $q -EA 0).ProcessName)"; [K]::ShowWindow($g.MainWindowHandle,6)|Out-Null; Start-Sleep 1; [K]::ShowWindow($g.MainWindowHandle,9)|Out-Null; [K]::SetForegroundWindow($g.MainWindowHandle)|Out-Null; Start-Sleep 2; "foreground is game: $([K]::GetForegroundWindow() -eq $g.MainWindowHandle)"
'keys go to the game window only'
Tap 0x0D; Start-Sleep 4; Dn 0x57; Start-Sleep 3; Dn 0x41; Start-Sleep -m 900; Up 0x41; Dn 0x20; Start-Sleep 2; Up 0x20; Tap 0x51; Start-Sleep 2; Dn 0x44; Start-Sleep -m 600; Up 0x44; Start-Sleep 3; Up 0x57
Tap 0x1B; Start-Sleep 2; $t=Get-Date; Tap 0x1B; $g.WaitForExit(20000)|Out-Null; "closed by Esc: $($g.HasExited) after $(((Get-Date)-$t).TotalSeconds) s"; Stop-Transcript
