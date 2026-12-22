<#
.SYNOPSIS
  Read-only runtime resource monitor for Evoto AI (CPU, RAM, GPU, VRAM, Network, Wall-clock).
  Does NOT hook, inject, modify, or bypass any Evoto process or file.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\tools\measure_evoto_runtime.ps1 -DurationSeconds 60 -OutCsv .\evoto_runtime_log.csv
#>
param(
  [int]$DurationSeconds = 60,
  [int]$IntervalMs = 500,
  [string]$OutCsv = ".\evoto_runtime_log.csv"
)

$ErrorActionPreference = "SilentlyContinue"
$start = Get-Date
$end = $start.AddSeconds($DurationSeconds)
$rows = New-Object System.Collections.Generic.List[object]

Write-Host "Monitoring Evoto.exe / Evoto-worker.exe for $DurationSeconds seconds (read-only)..."
Write-Host "Start a normal portrait enhancement/export inside Evoto now."

while ((Get-Date) -lt $end) {
  $ts = (Get-Date).ToString("o")
  $elapsed = [math]::Round(((Get-Date) - $start).TotalSeconds, 2)

  $evoto = Get-Process -Name "Evoto" | Select-Object -First 1
  $worker = Get-Process -Name "Evoto-worker" | Select-Object -First 1

  $evCpu = if ($evoto) { [math]::Round($evoto.CPU, 2) } else { 0 }
  $evRamMb = if ($evoto) { [math]::Round($evoto.WorkingSet64 / 1MB, 1) } else { 0 }
  $wkCpu = if ($worker) { [math]::Round($worker.CPU, 2) } else { 0 }
  $wkRamMb = if ($worker) { [math]::Round($worker.WorkingSet64 / 1MB, 1) } else { 0 }

  # Query NVIDIA GPU utilization & VRAM via nvidia-smi if available (read-only)
  $gpuUtil = ""
  $vramMb = ""
  $nvsmi = & nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null
  if ($nvsmi) {
    $parts = ($nvsmi | Select-Object -First 1).Split(",")
    if ($parts.Count -ge 2) {
      $gpuUtil = $parts[0].Trim()
      $vramMb = $parts[1].Trim()
    }
  }

  # Network bytes sent/received delta (total adapter; check if cloud API traffic spikes during edit)
  $netStats = Get-NetAdapterStatistics | Where-Object { $_.ReceivedBytes -gt 0 -or $_.SentBytes -gt 0 } | Measure-Object -Property ReceivedBytes, SentBytes -Sum
  $rxBytes = if ($netStats) { ($netStats | Where-Object { $_.Property -eq "ReceivedBytes" }).Sum } else { 0 }
  $txBytes = if ($netStats) { ($netStats | Where-Object { $_.Property -eq "SentBytes" }).Sum } else { 0 }

  $row = [PSCustomObject]@{
    Timestamp = $ts
    ElapsedSec = $elapsed
    EvotoRunning = [bool]$evoto
    EvotoCpuSec = $evCpu
    EvotoRamMB = $evRamMb
    WorkerRunning = [bool]$worker
    WorkerCpuSec = $wkCpu
    WorkerRamMB = $wkRamMb
    GpuUtilPct = $gpuUtil
    VramUsedMB = $vramMb
    NetRxBytes = $rxBytes
    NetTxBytes = $txBytes
  }
  $rows.Add($row)
  Start-Sleep -Milliseconds $IntervalMs
}

$rows | Export-Csv -Path $OutCsv -NoTypeInformation -Encoding UTF8

$peakEvRam = ($rows | Measure-Object -Property EvotoRamMB -Maximum).Maximum
$peakWkRam = ($rows | Measure-Object -Property WorkerRamMB -Maximum).Maximum
$peakVram = ($rows | Where-Object { $_.VramUsedMB -ne "" } | ForEach-Object { [double]$_.VramUsedMB } | Measure-Object -Maximum).Maximum
$peakGpu = ($rows | Where-Object { $_.GpuUtilPct -ne "" } | ForEach-Object { [double]$_.GpuUtilPct } | Measure-Object -Maximum).Maximum
$dRx = ($rows[-1].NetRxBytes - $rows[0].NetRxBytes) / 1KB
$dTx = ($rows[-1].NetTxBytes - $rows[0].NetTxBytes) / 1KB

Write-Host ""
Write-Host "=== Summary ==="
Write-Host "CSV Log          : $OutCsv ($($rows.Count) samples)"
Write-Host "Evoto Peak RAM   : $peakEvRam MB"
Write-Host "Worker Peak RAM  : $peakWkRam MB"
Write-Host "GPU Peak Util    : $peakGpu %"
Write-Host "GPU Peak VRAM    : $peakVram MB"
Write-Host "Net Delta RX/TX  : $([math]::Round($dRx, 1)) KB / $([math]::Round($dTx, 1)) KB"
