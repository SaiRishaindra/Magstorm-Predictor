# Downloads regional 15-min GPS TEC CDF files for every Main-Phase onset date (1998-2026).
# Source: NASA SPDF, https://spdf.gsfc.nasa.gov/pub/data/gps/tec15min_igs/
# ~1650 files, ~1.1MB each, ~1.8GB total. Safe to re-run -- skips files already downloaded
# (and re-downloads anything already on disk that's suspiciously small/truncated).
# Real 404s (genuine gaps in the archive) are logged as such, not retried.
# Transient network/DNS errors are retried a few times before being logged as failures --
# rapid-fire requests to the same host can trip DNS-cache throttling on some routers/ISPs.

# Windows PowerShell 5.1 defaults to an old TLS version that NASA's HTTPS servers reject.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$datesFile = "$PSScriptRoot\tec_onset_dates.txt"
$outDir    = "$PSScriptRoot\tec_cache"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$dates = Get-Content $datesFile
$total = $dates.Count
$ok = 0; $skipped = 0; $missing = 0
$missingLog = "$outDir\_missing_dates.txt"
if (Test-Path $missingLog) { Remove-Item $missingLog }

$userAgent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
$maxRetries = 4
$minValidBytes = 500000  # real files are ~1.1MB; anything under this is a truncated download

for ($i = 0; $i -lt $total; $i++) {
    $d = $dates[$i]
    $year = $d.Substring(0, 4)
    $fname = "gps_tec15min_igs_${d}_v01.cdf"
    $outPath = "$outDir\$fname"
    $tmpPath = "$outPath.part"
    $url = "https://spdf.gsfc.nasa.gov/pub/data/gps/tec15min_igs/$year/$fname"

    if (Test-Path $outPath) {
        # A file already exists -- but if a previous run got killed mid-download, it could be
        # sitting there truncated and silently skipped forever without this check.
        if ((Get-Item $outPath).Length -ge $minValidBytes) {
            $skipped++
            continue
        }
        Remove-Item $outPath  # truncated leftover -- delete and re-download below
    }
    if (Test-Path $tmpPath) { Remove-Item $tmpPath }  # leftover partial from a killed run

    $attempt = 0
    $success = $false
    $lastStatus = $null
    $lastMsg = $null

    while (-not $success -and $attempt -lt $maxRetries) {
        $attempt++
        try {
            # Download to a .part temp file first -- if the process gets killed mid-transfer,
            # the real $outPath filename never exists in a half-written state.
            Invoke-WebRequest -Uri $url -OutFile $tmpPath -TimeoutSec 30 -ErrorAction Stop -UserAgent $userAgent
            $fileSize = (Get-Item $tmpPath).Length
            if ($fileSize -lt $minValidBytes) {
                throw "Downloaded file too small ($fileSize bytes) -- likely truncated"
            }
            Move-Item $tmpPath $outPath
            $success = $true
        } catch {
            $lastStatus = $_.Exception.Response.StatusCode.value__
            $lastMsg = $_.Exception.Message
            if (Test-Path $tmpPath) { Remove-Item $tmpPath }

            if ($lastStatus -eq 404) {
                break  # real gap in the archive -- no point retrying
            }
            # transient error (DNS/timeout/connection/truncation) -- back off and retry
            Start-Sleep -Milliseconds (500 * $attempt)
        }
    }

    if ($success) {
        $ok++
    } else {
        $missing++
        Add-Content -Path $missingLog -Value "$d`t$lastStatus`t$lastMsg`t(after $attempt attempt(s))"
    }

    Start-Sleep -Milliseconds 150  # small gap between requests -- avoid hammering DNS/server

    if (($i + 1) % 50 -eq 0) {
        Write-Host "[$($i+1)/$total] ok=$ok skipped=$skipped missing=$missing"
    }
}

Write-Host ""
Write-Host "Done. ok=$ok skipped=$skipped missing=$missing (see $missingLog for gaps)"
