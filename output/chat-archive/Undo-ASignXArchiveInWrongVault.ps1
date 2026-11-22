$ErrorActionPreference = 'Stop'
$vaultRoot = (Resolve-Path -LiteralPath 'D:\Second Brain').Path.TrimEnd('\')
$stagedRoot = 'C:\Users\Xyan\Desktop\Applications\ASignX ML\output\chat-archive\2026-10-28-asignx-model'
$backupRoot = 'C:\Users\Xyan\Desktop\Applications\ASignX ML\output\chat-archive\wrong-vault-undo-backup-2026-10-28'
$files = @(
    '05 Sources\Chats\2026-10-28 - ASignX Model - Chat History.md'
    '09 System\Attachments\Chat Archives\2026-10-28 - ASignX Model.messages.json'
    '09 System\Attachments\Chat Archives\2026-10-28 - ASignX Model.manifest.json'
    '02 Projects\Develop ASignX Recognition - Chat Handoff.md'
)
$entries = foreach ($relative in $files) {
    $target = [IO.Path]::GetFullPath((Join-Path $vaultRoot $relative))
    if (-not $target.StartsWith($vaultRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe undo target' }
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) { continue }
    $staged = Join-Path $stagedRoot $relative
    $currentText = [IO.File]::ReadAllText($target).Replace("`r`n","`n").TrimEnd("`r","`n")
    $stagedText = [IO.File]::ReadAllText($staged).Replace("`r`n","`n").TrimEnd("`r","`n")
    if ($currentText -cne $stagedText) { throw "Note content changed; preserve it for separate review: $target" }
    [pscustomobject]@{Target=$target; Relative=$relative; Hash=(Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash}
}
foreach ($entry in $entries) {
    $backup = Join-Path $backupRoot $entry.Relative
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($backup)) | Out-Null
    if (Test-Path -LiteralPath $backup -PathType Leaf) {
        if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash -ne $entry.Hash) { throw 'A different undo backup already exists' }
    } else { Copy-Item -LiteralPath $entry.Target -Destination $backup }
    if ((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash -ne $entry.Hash) { throw 'Undo backup verification failed' }
}
foreach ($entry in $entries) {
    if ((Get-FileHash -LiteralPath $entry.Target -Algorithm SHA256).Hash -ne $entry.Hash) { throw 'Note changed during undo; stopping' }
    Remove-Item -LiteralPath $entry.Target
}
# These two directories were created by this archive operation. The parent
# Attachments directory predates it and is intentionally preserved.
$removedDirectories = @()
foreach ($relative in @('05 Sources\Chats','09 System\Attachments\Chat Archives')) {
    $target = [IO.Path]::GetFullPath((Join-Path $vaultRoot $relative))
    if (-not $target.StartsWith($vaultRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Unsafe directory target' }
    if ((Test-Path -LiteralPath $target -PathType Container) -and @(Get-ChildItem -LiteralPath $target -Force).Count -eq 0) {
        [IO.Directory]::Delete($target,$false)
        $removedDirectories += $target
    }
}
[pscustomobject]@{RemovedFiles=@($entries | ForEach-Object Target); RemovedEmptyDirectories=$removedDirectories; PreservedBackup=$backupRoot} | ConvertTo-Json -Depth 3
