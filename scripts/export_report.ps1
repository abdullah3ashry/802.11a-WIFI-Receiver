# Converts native docs/CIE478_Project_Report.docx -> docs/CIE478_Project_Report.pdf
# using Microsoft Word (strict 45s timeout), falling back automatically to headless
# Microsoft Edge from build/report/report.html if Word COM is slow or unavailable.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\export_report.ps1

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$html = Join-Path $root 'build\report\report.html'
$docx = Join-Path $root 'docs\CIE478_Project_Report.docx'
$pdf  = Join-Path $root 'docs\CIE478_Project_Report.pdf'

if (-not (Test-Path $docx)) {
    throw "Missing $docx — run python scripts/build_report.py first."
}
if (Test-Path $pdf) { Remove-Item $pdf -Force }

$wordOk = $false
$beforeIds = @(Get-Process WINWORD -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)

$job = Start-Job -ScriptBlock {
    param($docxPath, $pdfPath)
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.ScreenUpdating = $false
    try {
        $doc = $word.Documents.Open($docxPath, $false, $false)
        $doc.Repaginate()
        $doc.Fields.Update() | Out-Null
        if ($doc.TablesOfContents.Count -ge 1) {
            $doc.TablesOfContents.Item(1).Update()
        }
        $doc.Save()
        $doc.ExportAsFixedFormat($pdfPath, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1)
        $doc.Close($false)
        "OK"
    }
    finally {
        $word.Quit()
        [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    }
} -ArgumentList $docx, $pdf

$done = Wait-Job $job -Timeout 45
if ($done) {
    $res = Receive-Job $job -ErrorAction SilentlyContinue
    if (($res -contains 'OK') -and (Test-Path $pdf)) {
        $wordOk = $true
        Write-Output "Exported PDF via Word COM."
    } else {
        Write-Output "Word COM job did not produce PDF; falling back to headless Edge..."
    }
} else {
    Write-Output "Word COM timed out after 45s; stopping job and falling back to headless Edge..."
    Stop-Job $job -ErrorAction SilentlyContinue
    foreach ($p in Get-Process WINWORD -ErrorAction SilentlyContinue) {
        if ($beforeIds -notcontains $p.Id) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
Remove-Job $job -Force -ErrorAction SilentlyContinue

if (-not $wordOk) {
    $edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
    if (-not (Test-Path $edge)) {
        $edge = 'C:\Program Files\Microsoft\Edge\Application\msedge.exe'
    }
    if (-not (Test-Path $edge)) {
        throw "Neither Word COM nor Microsoft Edge was able to generate $pdf."
    }
    $uri = ([System.Uri]$html).AbsoluteUri
    & $edge --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$pdf" "$uri" | Out-Null
    # Wait briefly for Edge subprocess flush if needed
    for ($k = 0; $k -lt 20; $k++) {
        if ((Test-Path $pdf) -and ((Get-Item $pdf).Length -gt 0)) { break }
        Start-Sleep -Milliseconds 250
    }
    if (-not (Test-Path $pdf)) {
        throw "Headless Edge failed to create $pdf"
    }
    Write-Output "Exported PDF via headless Microsoft Edge."
}

$docxMB = [Math]::Round((Get-Item $docx).Length / 1MB, 2)
$pdfMB  = [Math]::Round((Get-Item $pdf).Length / 1MB, 2)
Write-Output "DOCX: $docx ($docxMB MB)"
Write-Output "PDF : $pdf ($pdfMB MB)"
