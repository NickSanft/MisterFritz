<#
.SYNOPSIS
  What Fritz costs the GPU, animating against parked: Spike 0's GPU row,
  and plan 18's protocol for measuring him (section Risks 4).

.DESCRIPTION
  Run while Mister Fritz is running and on screen, on an otherwise idle
  desktop, on AC power, with the mouse untouched. Each run waits 3 s, then
  samples Windows' "GPU Engine" counters (what Task Manager reads) for
  -Seconds with Fritz animating; presses Ctrl+Alt+H to park him, waits 3 s,
  samples again; then presses Ctrl+Alt+H to bring him back. -Runs runs.

  It reports, per GPU adapter, the total 3D-engine use of every process in
  both states and the difference, the honest price of Fritz (the desktop
  compositor, dwm.exe, does part of the work of drawing him, and that is
  billed to dwm, not to Fritz); dwm's and Fritz's WebView2 GPU process's own
  shares; each state's busiest second; and which adapter Fritz renders on.
  Each is the mean over the runs, with the lowest and highest run. A run's
  figure is the mean over the samples it took, not the seconds asked for.

  What he does while it samples is the scenario: a dev build's
  diagnostics.render sets it (desktop/docs/SPIKE0.md); -Label names it.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File desktop\scripts\spike0-gpu.ps1 -Seconds 60 -Runs 3 -Label "looped read"
#>
param([int]$Seconds = 60, [int]$Runs = 3, [string]$Label = '')
$ErrorActionPreference = 'Stop'
if ($Seconds -lt 1 -or $Runs -lt 1) { throw "-Seconds and -Runs must be 1 or more." }

Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class SpikeKeys {
  [DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
  public static void CtrlAlt(byte key) {
    keybd_event(0x11,0,0,UIntPtr.Zero); keybd_event(0x12,0,0,UIntPtr.Zero);
    keybd_event(key,0,0,UIntPtr.Zero); System.Threading.Thread.Sleep(60);
    keybd_event(key,0,2,UIntPtr.Zero); keybd_event(0x12,0,2,UIntPtr.Zero); keybd_event(0x11,0,2,UIntPtr.Zero);
  }
}
"@

$gpuProc = Get-CimInstance Win32_Process -Filter "Name='msedgewebview2.exe'" |
  Where-Object { $_.CommandLine -match 'webview-exe-name=mister-fritz-desktop.exe' -and $_.CommandLine -match '--type=gpu-process' } |
  Select-Object -First 1
if (-not $gpuProc) { throw "Mister Fritz isn't running (no WebView2 GPU process for mister-fritz-desktop.exe)." }
$fritz = $gpuProc.ProcessId
# The compositor in Fritz's own session (fast user switching or RDP adds more).
$dwm = (Get-Process dwm | Where-Object SessionId -eq $gpuProc.SessionId | Select-Object -First 1).Id
if (-not $dwm) { throw "No dwm.exe in Fritz's session." }

# One state: per adapter, the mean over the samples taken of the sum over
# processes and engines, dwm's and Fritz's parts of it, and its busiest second.
function Sample([string]$what) {
  Write-Host "  waiting 3 s, then sampling $Seconds s: $what..."
  Start-Sleep -Seconds 3
  # A process that exits mid-sample makes Get-Counter report an invalid
  # sample; that must not end the run (Fritz would be left parked).
  $sets = @(Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage' -SampleInterval 1 -MaxSamples $Seconds -ErrorAction SilentlyContinue)
  $taken = $sets.Count
  if ($taken -eq 0) { throw "No GPU samples could be taken." }
  if ($taken -lt $Seconds) { Write-Host "  ($taken samples of the $Seconds asked for)" }
  $byLuid = @{}
  foreach ($set in $sets) {
    $second = @{}
    foreach ($s in $set.CounterSamples) {
      if ($s.Status -eq 0 -and $s.InstanceName -match '^pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)_') {
        $procId = [int]$Matches[1]
        $luid = $Matches[2]
        if (-not $byLuid.ContainsKey($luid)) {
          $byLuid[$luid] = [pscustomobject]@{ Total = 0.0; Dwm = 0.0; Fritz = 0.0; Busiest = 0.0 }
        }
        $a = $byLuid[$luid]
        $a.Total += $s.CookedValue
        if ($procId -eq $dwm) { $a.Dwm += $s.CookedValue }
        if ($procId -eq $fritz) { $a.Fritz += $s.CookedValue }
        $second[$luid] = [double]$second[$luid] + $s.CookedValue
      }
    }
    foreach ($luid in $second.Keys) {
      if ($second[$luid] -gt $byLuid[$luid].Busiest) { $byLuid[$luid].Busiest = $second[$luid] }
    }
  }
  foreach ($a in $byLuid.Values) {
    $a.Total /= $taken
    $a.Dwm /= $taken
    $a.Fritz /= $taken
  }
  $byLuid
}

$results = @()
for ($run = 1; $run -le $Runs; $run++) {
  Write-Host "Run $run of $Runs"
  $animating = Sample 'Fritz animating'
  [SpikeKeys]::CtrlAlt(0x48)   # Ctrl+Alt+H: park
  try {
    $parked = Sample 'Fritz parked'
  } finally {
    [SpikeKeys]::CtrlAlt(0x48) # and back, whatever happened (an error, Ctrl+C)
  }
  $results += [pscustomobject]@{ Animating = $animating; Parked = $parked }
}

# One figure of one state on one adapter, run by run (0 where it was idle).
function Runs([string]$luid, [string]$state, [string]$field) {
  foreach ($r in $results) {
    $x = ($r.$state)[$luid]
    if ($x) { [double]$x.$field } else { 0.0 }
  }
}

# The mean over the runs, and the lowest and highest run.
function Spread([double[]]$v) {
  $m = $v | Measure-Object -Average -Minimum -Maximum
  '{0,6:N2} ({1:N2} to {2:N2})' -f $m.Average, $m.Minimum, $m.Maximum
}

$luids = @($results | ForEach-Object { $_.Animating.Keys; $_.Parked.Keys } | Sort-Object -Unique)
$fritzAdapter = $luids | Sort-Object { (Runs $_ 'Animating' 'Fritz' | Measure-Object -Sum).Sum } -Descending | Select-Object -First 1
$named = if ($Label) { ": $Label" } else { '' }
Write-Host ""
Write-Host "3D engine use, percent of one adapter, mean (lowest to highest run) over $Runs runs of $Seconds s$named"
foreach ($luid in $luids) {
  $mark = if ($luid -eq $fritzAdapter) { '   <- Fritz renders here' } else { '' }
  $difference = @(for ($i = 0; $i -lt $Runs; $i++) { (@(Runs $luid 'Animating' 'Total'))[$i] - (@(Runs $luid 'Parked' 'Total'))[$i] })
  "{0}{1}" -f $luid, $mark
  "   total       animating {0}   parked {1}" -f (Spread (Runs $luid 'Animating' 'Total')), (Spread (Runs $luid 'Parked' 'Total'))
  "   difference            {0}" -f (Spread $difference)
  "   busiest s   animating {0}   parked {1}" -f (Spread (Runs $luid 'Animating' 'Busiest')), (Spread (Runs $luid 'Parked' 'Busiest'))
  "   dwm         animating {0}   parked {1}" -f (Spread (Runs $luid 'Animating' 'Dwm')), (Spread (Runs $luid 'Parked' 'Dwm'))
  "   Fritz       animating {0}   parked {1}" -f (Spread (Runs $luid 'Animating' 'Fritz')), (Spread (Runs $luid 'Parked' 'Fritz'))
}
Write-Host ""
Write-Host "Record the 'difference' on Fritz's adapter. Task Manager's Performance tab"
Write-Host "names the adapters; the one whose 3D graph moved is Fritz's. The desk's log"
Write-Host "names his renderer ('his renderer:'), which should be the integrated GPU."
