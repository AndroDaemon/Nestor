#requires -Version 5.1
<#
.SYNOPSIS
  Run the browser smoke test for the Nestor UI (tests/ui/cdp-ui-test.js).

.DESCRIPTION
  Starts `python -m nestor serve` on a copy of the library, opens a headless
  Chromium browser with the DevTools protocol, runs the CDP suite and stops
  everything again. Point -WorkDir at an isolated copy: the suite creates and
  deletes projects and renames a speaker (then undoes it).

.PARAMETER WorkDir
  Library folder for `nestor serve` (the one with output/, peaks/, settings.json).

.PARAMETER Record
  Recording id to open. Default: the first done recording with 400+ segments.

.PARAMETER Port
  Port for nestor serve. Default 8766.

.PARAMETER CdpPort
  Browser debugging port. Default 9222.

.PARAMETER EdgePath
  Path to msedge.exe / chrome.exe. Default: the usual install locations.

.EXAMPLE
  .\tests\ui\run-ui-tests.ps1 -WorkDir $env:TEMP\nestor-ui-lib
#>
param(
  [Parameter(Mandatory = $true)][string]$WorkDir,
  [string]$Record = '',
  [int]$Port = 8766,
  [int]$CdpPort = 9222,
  [string]$EdgePath = ''
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$suite = Join-Path $PSScriptRoot 'cdp-ui-test.js'
$work = (Resolve-Path $WorkDir).Path
$stamp = [guid]::NewGuid().ToString('N').Substring(0, 8)
$outLog = Join-Path $env:TEMP "nestor-ui-serve-$stamp.out.log"
$errLog = Join-Path $env:TEMP "nestor-ui-serve-$stamp.err.log"
$profile = Join-Path $env:TEMP "nestor-ui-edge-$stamp"

if (-not (Test-Path (Join-Path $work 'output'))) {
  throw "No output/ folder in $work. Point -WorkDir at a library copy."
}

$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = 'python' }

$node = Get-Command node -ErrorAction SilentlyContinue
if (-not $node) { throw 'Node.js 22+ is required, node was not found on PATH.' }

if (-not $EdgePath) {
  $candidates = @()
  if (${env:ProgramFiles(x86)}) { $candidates += Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe' }
  if ($env:ProgramFiles) { $candidates += Join-Path $env:ProgramFiles 'Microsoft\Edge\Application\msedge.exe' }
  if ($env:ProgramFiles) { $candidates += Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe' }
  if (${env:ProgramFiles(x86)}) { $candidates += Join-Path ${env:ProgramFiles(x86)} 'Google\Chrome\Application\chrome.exe' }
  $EdgePath = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $EdgePath -or -not (Test-Path $EdgePath)) {
  throw 'Chromium browser not found. Pass -EdgePath C:\path\to\msedge.exe.'
}

$serve = $null
$edgePids = @()
$exitCode = 1

try {
  Write-Host "Starting nestor serve on port $Port (work dir: $work) ..."
  $serveArgs = "-m nestor serve --port $Port --work-dir `"$work`""
  $serve = Start-Process -FilePath $python -ArgumentList $serveArgs `
    -WorkingDirectory $root -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $outLog -RedirectStandardError $errLog

  $url = $null
  $pattern = "http://127\.0\.0\.1:$Port/\?token=[A-Za-z0-9_\-]+"
  for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    $text = ''
    if (Test-Path $outLog) { $text += (Get-Content $outLog -Raw -ErrorAction SilentlyContinue) }
    if (Test-Path $errLog) { $text += (Get-Content $errLog -Raw -ErrorAction SilentlyContinue) }
    $m = [regex]::Match([string]$text, $pattern)
    if ($m.Success) { $url = $m.Value; break }
    if ($serve.HasExited) { break }
  }
  if (-not $url) {
    $tail = ''
    foreach ($f in @($outLog, $errLog)) { if (Test-Path $f) { $tail += (Get-Content $f -Tail 12 | Out-String) } }
    throw "Server did not print a token link. Tail:`n$tail"
  }

  New-Item -ItemType Directory -Path $profile -Force | Out-Null
  Write-Host 'Starting headless browser ...'
  $edgeArgs = @(
    '--headless=new', '--disable-gpu', "--remote-debugging-port=$CdpPort",
    '--remote-allow-origins=*', "--user-data-dir=`"$profile`"",
    '--no-first-run', '--no-default-browser-check',
    '--autoplay-policy=no-user-gesture-required', '--window-size=1400,1000',
    $url
  ) -join ' '
  Start-Process -FilePath $EdgePath -ArgumentList $edgeArgs | Out-Null

  $ready = $false
  for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    try {
      $targets = Invoke-RestMethod "http://127.0.0.1:$CdpPort/json" -TimeoutSec 2
      if ($targets | Where-Object { $_.type -eq 'page' -and $_.url -like "*127.0.0.1:$Port*" }) { $ready = $true; break }
    } catch { }
  }
  if (-not $ready) { throw "Browser did not expose the page on CDP port $CdpPort." }
  $edgePids = @(Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains($profile) } |
    ForEach-Object { $_.ProcessId })

  $env:CDP_PORT = "$CdpPort"
  $env:NESTOR_UI_PORT = "$Port"
  if ($Record) { $env:NESTOR_UI_RECORD = $Record } else { Remove-Item Env:\NESTOR_UI_RECORD -ErrorAction SilentlyContinue }

  Write-Host 'Running UI suite ...'
  & $node.Source $suite
  $exitCode = $LASTEXITCODE
} finally {
  foreach ($procId in $edgePids) { Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue }
  Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains($profile) } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  if ($serve -and -not $serve.HasExited) { Stop-Process -Id $serve.Id -Force -ErrorAction SilentlyContinue }
  Start-Sleep -Milliseconds 500
  Remove-Item $profile -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item $outLog, $errLog -Force -ErrorAction SilentlyContinue
}

exit $exitCode
