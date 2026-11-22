Start-Sleep -Seconds 8
$taskApps = @(Get-Process -Name ChatGPT -ErrorAction SilentlyContinue | Where-Object { $_.Path -like 'C:\Program Files\WindowsApps\OpenAI.Codex_*\app\ChatGPT.exe' })
if (-not $taskApps) { exit 1 }
$taskExe = $taskApps[0].Path
$taskConfig = Get-Content -LiteralPath 'C:\Users\Xyan\.codex\config.toml' -Raw
$taskMatch = [regex]::Match($taskConfig, '(?ms)^\[mcp_servers\.agentaemory\].*?bearer_token_env_var\s*=\s*"([^"]+)"')
if ($taskMatch.Success) {
    $taskName = $taskMatch.Groups[1].Value
    $taskValue = [Environment]::GetEnvironmentVariable($taskName, 'User')
    if ($taskValue) { [Environment]::SetEnvironmentVariable($taskName, $taskValue, 'Process') }
}
foreach ($taskApp in $taskApps) { if ($taskApp.MainWindowHandle -ne 0) { $null = $taskApp.CloseMainWindow() } }
Start-Sleep -Seconds 5
Get-Process -Name ChatGPT -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $taskExe } | Stop-Process
Start-Sleep -Seconds 2
Start-Process -FilePath $taskExe -WindowStyle Hidden
