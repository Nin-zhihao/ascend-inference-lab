param([string]$Root = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
$lines = Get-Content -LiteralPath (Join-Path $Root SOURCE-SHA256.txt) -Encoding utf8
if (!$lines) { throw 'Empty manifest' }
foreach ($entry in $lines) {
    if ($entry -notmatch '^([a-f0-9]{64})  (.+)$') { throw 'Invalid manifest entry' }
    $digest = $Matches[1]
    $file = $Matches[2]
    if ($file -match '(^/|\\|:|(^|/)\.\.(/|$))') { throw 'Invalid relative path' }
    if ((Get-FileHash -LiteralPath (Join-Path $Root $file)).Hash -ne $digest) { throw "Mismatch: $file" }
}
Write-Output "SHA256 OK: $($lines.Count) files"
