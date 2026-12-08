"""Poll Windows GPU process memory and report WDDM shared-memory spill.

Any non-zero Shared Usage that grows during decode means the process crossed the Windows WDDM
dedicated-memory budget and is paging over PCIe. That is the "cliff" described in docs/TUNING.md.

Usage:
    .\harness\vram_probe.ps1 -Seconds 60
    .\harness\vram_probe.ps1 -Seconds 600 -Csv vram.csv
"""
param(
    [int]$Seconds = 60,
    [double]$Interval = 1.0,
    [string]$Csv = ""
)

$counter = '\GPU Process Memory(*)\Shared Usage'
$dedicated = '\GPU Process Memory(*)\Dedicated Usage'
$rows = @()
$deadline = (Get-Date).AddSeconds($Seconds)

Write-Host "Sampling $counter every $Interval s for $Seconds s. Ctrl+C to stop."
while ((Get-Date) -lt $deadline) {
    try {
        $shared = (Get-Counter $counter -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -ne '_total' } |
            Measure-Object -Property CookedValue -Sum
        $ded = (Get-Counter $dedicated -ErrorAction Stop).CounterSamples |
            Where-Object { $_.InstanceName -ne '_total' } |
            Measure-Object -Property CookedValue -Sum
        $row = [pscustomobject]@{
            time     = (Get-Date).ToString('HH:mm:ss')
            sharedMB = [math]::Round($shared.Sum / 1MB, 1)
            dedMB    = [math]::Round($ded.Sum / 1MB, 1)
        }
        $rows += $row
        $flag = if ($row.sharedMB -gt 0) { '  <-- WDDM SPILL' } else { '' }
        Write-Host ("{0}  dedicated={1,8:N1} MiB  shared={2,8:N1} MiB{3}" -f $row.time, $row.dedMB, $row.sharedMB, $flag)
    } catch {
        Write-Host "Counter unavailable: $($_.Exception.Message)"
    }
    Start-Sleep -Milliseconds ([int]($Interval * 1000))
}

if ($Csv) {
    $rows | Export-Csv -Path $Csv -NoTypeInformation
    Write-Host "Wrote $Csv"
}

$peak = ($rows | Measure-Object -Property sharedMB -Maximum).Maximum
Write-Host ("Peak shared usage: {0:N1} MiB" -f $peak)
if ($peak -gt 0) {
    Write-Host "Verdict: crossed the WDDM cliff. Lower --moe-host-mb or --prefill-chunk." -ForegroundColor Yellow
    exit 1
}
Write-Host "Verdict: clean, no shared-memory spill." -ForegroundColor Green
