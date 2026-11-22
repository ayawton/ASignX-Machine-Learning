$ErrorActionPreference = 'Stop'
$archiveRoot = 'C:\Users\Xyan\Desktop\Applications\ASignX ML\output\chat-archive\2026-10-28-asignx-model-shared-vault'
$vaultRoot = (Resolve-Path -LiteralPath 'D:\Shared memory of agents').Path.TrimEnd('\')
$files = @(
    'agents\codex\projects\asignx-machine-learning\chat-history-2026-10-28.md'
    'agents\codex\projects\asignx-machine-learning\project-memory-2026-10-28.md'
    'agents\codex\projects\asignx-machine-learning\archive-2026-10-28\chat-messages.json'
    'agents\codex\projects\asignx-machine-learning\archive-2026-10-28\archive-manifest.json'
)
$entries = foreach ($relative in $files) {
    $source = Join-Path $archiveRoot $relative
    $destination = [IO.Path]::GetFullPath((Join-Path $vaultRoot $relative))
    if (-not $destination.StartsWith($vaultRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe archive destination' }
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw 'Missing staged archive file' }
    $hash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    $exists = Test-Path -LiteralPath $destination -PathType Leaf
    if ($exists -and (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ne $hash) {
        throw "Existing note would be overwritten; save stopped: $destination"
    }
    [pscustomobject]@{Source=$source;Destination=$destination;Hash=$hash;Exists=$exists}
}
foreach ($entry in $entries) {
    if (-not $entry.Exists) {
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($entry.Destination)) | Out-Null
        Copy-Item -LiteralPath $entry.Source -Destination $entry.Destination
    }
    if ((Get-FileHash -LiteralPath $entry.Destination -Algorithm SHA256).Hash -ne $entry.Hash) { throw 'Vault copy hash verification failed' }
}
$entries | Select-Object Destination,Hash | ConvertTo-Json -Depth 3
