$ErrorActionPreference = 'Stop'
$archiveRoot = 'C:\Users\Xyan\Desktop\Applications\ASignX ML\output\chat-archive\2026-10-28-asignx-model'
$vaultRoot = (Resolve-Path -LiteralPath 'D:\Second Brain').Path.TrimEnd('\')
$relativeFiles = @(
    '05 Sources\Chats\2026-10-28 - ASignX Model - Chat History.md'
    '09 System\Attachments\Chat Archives\2026-10-28 - ASignX Model.messages.json'
    '09 System\Attachments\Chat Archives\2026-10-28 - ASignX Model.manifest.json'
    '02 Projects\Develop ASignX Recognition - Chat Handoff.md'
)
$publishedHashes = @{
    '05 Sources\Chats\2026-10-28 - ASignX Model - Chat History.md' = '62C9DBBE5AB5C076C7B6DAEF47FA3C3C13B9201044F0442063C7E70B60338A37'
    '09 System\Attachments\Chat Archives\2026-10-28 - ASignX Model.manifest.json' = '3CBCF2D96606C6EE47C771270FC98E12F01202870334B45396A1298CD1C4FFF8'
}
$entries = foreach ($relativeFile in $relativeFiles) {
    $archiveSource = Join-Path $archiveRoot $relativeFile
    $vaultDestination = [IO.Path]::GetFullPath((Join-Path $vaultRoot $relativeFile))
    if (-not $vaultDestination.StartsWith($vaultRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Archive destination is outside the selected vault: $vaultDestination"
    }
    if (-not (Test-Path -LiteralPath $archiveSource -PathType Leaf)) { throw "Missing staged archive: $archiveSource" }
    $sourceHash = (Get-FileHash -LiteralPath $archiveSource -Algorithm SHA256).Hash
    $alreadyPresent = Test-Path -LiteralPath $vaultDestination -PathType Leaf
    if ($alreadyPresent) {
        $existingHash = (Get-FileHash -LiteralPath $vaultDestination -Algorithm SHA256).Hash
        if ($existingHash -ne $sourceHash) {
            if ($publishedHashes[$relativeFile] -ne $existingHash) {
                throw "An existing different note would be overwritten; archive was not copied: $vaultDestination"
            }
            $alreadyPresent = $false
        }
    }
    [pscustomobject]@{Source=$archiveSource; Destination=$vaultDestination; Hash=$sourceHash; AlreadyPresent=$alreadyPresent}
}
foreach ($entry in $entries) {
    if (-not $entry.AlreadyPresent) {
        $noteDirectory = [IO.Path]::GetDirectoryName($entry.Destination)
        [IO.Directory]::CreateDirectory($noteDirectory) | Out-Null
        Copy-Item -LiteralPath $entry.Source -Destination $entry.Destination
    }
    if ((Get-FileHash -LiteralPath $entry.Destination -Algorithm SHA256).Hash -ne $entry.Hash) {
        throw "Archive verification failed: $($entry.Destination)"
    }
}
$entries | Select-Object Destination,Hash | ConvertTo-Json -Depth 3
