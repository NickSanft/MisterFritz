<#
.SYNOPSIS
  What Mister Fritz holds of this PC's memory, process by process: the desktop
  app and each of its WebView2 processes, the brain, and Ollama, which runs
  his models (plan 26, E0).

.DESCRIPTION
  A look at one moment. It reads Windows' own counters and changes nothing, so
  he can be used meanwhile. For what a thing costs (a spoken reply, Settings'
  Model section), run it before and after.

  RAM        his alone in physical memory: "Memory" in Task Manager.
  Committed  what Windows has promised the process, in RAM or not. It counts
             against the PC's limit (RAM and page file together), and it
             includes what a model has on the graphics card.
  Card       memory of a graphics card's own.
  Shared     RAM lent to a graphics chip: all an integrated one has. Some of
             it may be in the process's RAM too, so don't add the two.

  All in MB as Task Manager has them (1,048,576 bytes). A WebView2 process
  that draws a page doesn't say which page, so they are told apart by their
  size alone. A process that ends while it looks is left out.

  How much of Ollama's RAM is old prompts: scripts/ollama_costs.py.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File desktop\scripts\memory.ps1 -Label "after a spoken reply"
#>
param([string]$Label = '')
$ErrorActionPreference = 'Stop'

$all = @(Get-CimInstance Win32_Process)
$byId = @{}
foreach ($p in $all) { $byId[[int]$p.ProcessId] = $p }

# The process that started this one, if it is still there: Windows gives a
# number out again once its process ends, so one younger than its child isn't.
function Get-Starter($p) {
  $s = $byId[[int]$p.ParentProcessId]
  if ($s -and $s.CreationDate -le $p.CreationDate) { $s }
}

# Whether $p is one of $ids or was started by one, however far back.
function Test-Under($p, [int[]]$ids) {
  for ($steps = 0; $p -and $steps -lt 20; $steps++) {
    if ($ids -contains [int]$p.ProcessId) { return $true }
    $p = Get-Starter $p
  }
  $false
}

# What a process of WebView2's is for, by the switches it was started with.
function Get-WebViewRole([string]$line) {
  if ($line -notmatch '--type=(\S+)') { return 'WebView2 itself' }
  switch ($Matches[1]) {
    'renderer' { return 'a page' }
    'gpu-process' { return 'graphics' }
    'crashpad-handler' { return 'crash reports' }
    'utility' { if ($line -match '--utility-sub-type=(\w+)') { return "$($Matches[1])" } }
  }
  $Matches[1]
}

$desk = @($all | Where-Object Name -eq 'mister-fritz-desktop.exe' | ForEach-Object { [int]$_.ProcessId })
$brain = @($all | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match '\bmain_(discord|local|telegram)\.py' } | ForEach-Object { [int]$_.ProcessId })
$ollama = @($all | Where-Object { $_.Name -match '^ollama( app)?\.exe$' } | ForEach-Object { [int]$_.ProcessId })

# Every process that is his, and what it is. The brain before the desk, which
# starts it.
$his = foreach ($p in $all) {
  $id = [int]$p.ProcessId
  $what = $null
  if (Test-Under $p $ollama) {
    $of = 'Ollama'
    $what = if ($p.Name -ne 'llama-server.exe') { $p.Name } elseif ($p.CommandLine -match ' -c (\d+)') { 'a model, with a context of {0:N0} tokens' -f [int]$Matches[1] } else { 'a model' }
  } elseif (Test-Under $p $brain) {
    $of = 'The brain'
    $what = if ($brain -contains $id -and $p.CommandLine -match '\b(main_\w+\.py)') { $Matches[1] } else { $p.Name }
  } elseif (Test-Under $p $desk) {
    $of = 'The desktop app'
    $what = if ($p.Name -eq 'msedgewebview2.exe') { Get-WebViewRole $p.CommandLine } else { $p.Name }
  }
  if ($what) { [pscustomobject]@{ Of = $of; What = $what; Id = $id; Ram = 0.0; Committed = 0.0; Card = 0.0; Shared = 0.0; Seen = $false } }
}
if (-not $his) { throw "Neither Mister Fritz nor Ollama is running." }
$rows = @{}
foreach ($h in $his) { $rows[$h.Id] = $h }

foreach ($c in Get-CimInstance Win32_PerfRawData_PerfProc_Process -Property IDProcess, WorkingSetPrivate, PrivateBytes) {
  $row = $rows[[int]$c.IDProcess]
  if ($row) { $row.Ram = $c.WorkingSetPrivate / 1MB; $row.Committed = $c.PrivateBytes / 1MB; $row.Seen = $true }
}
# One a graphics adapter for each process: none on a PC without one.
$gpu = Get-Counter '\GPU Process Memory(*)\Dedicated Usage', '\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue
foreach ($s in $gpu.CounterSamples) {
  if ($s.Status -eq 0 -and $s.InstanceName -match '^pid_(\d+)_' -and ($row = $rows[[int]$Matches[1]])) {
    if ($s.Path -like '*dedicated usage') { $row.Card += $s.CookedValue / 1MB } else { $row.Shared += $s.CookedValue / 1MB }
  }
}

function Write-Row([string]$what, $id, $r) {
  '{0,-46} {1,7} {2,8:N0} {3,10:N0} {4,8:N0} {5,8:N0}' -f $what, $id, $r.Ram, $r.Committed, $r.Card, $r.Shared
}
function Get-Sum($these) {
  $sum = @{}
  foreach ($of in 'Ram', 'Committed', 'Card', 'Shared') { $sum[$of] = ($these | Measure-Object $of -Sum).Sum }
  $sum
}

$named = if ($Label) { ": $Label" } else { '' }
"Mister Fritz's memory, in MB, $(Get-Date -Format 'yyyy-MM-dd HH:mm')$named"
''
'{0,-46} {1,7} {2,8} {3,10} {4,8} {5,8}' -f '', 'process', 'RAM', 'Committed', 'Card', 'Shared'
foreach ($of in 'The desktop app', 'The brain', 'Ollama') {
  $these = @($rows.Values | Where-Object { $_.Of -eq $of -and $_.Seen } | Sort-Object Ram -Descending)
  if (-not $these) { "$of isn't running."; continue }
  Write-Row $of '' (Get-Sum $these)
  foreach ($r in $these) { Write-Row "  $($r.What)" $r.Id $r }
}
$os = Get-CimInstance Win32_OperatingSystem     # in KB
''
'This PC: {0:N1} of {1:N1} GB of RAM free, and {2:N1} of the {3:N1} GB it can commit.' -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB), ($os.FreeVirtualMemory / 1MB), ($os.TotalVirtualMemorySize / 1MB)
