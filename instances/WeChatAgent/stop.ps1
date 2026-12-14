# One-click stopper for WeChatAgent instance
# Default: stops WeChatAgent python process. Use -All to also stop local GPU Voice (18081) & Image (18082) servers.
param(
    [switch]$All
)

Write-Host "=== Stopping WeChatAgent ===" -ForegroundColor Yellow

$targets = @("instances\WeChatAgent\run.py")
if ($All) {
    $targets += @("voice_server.py", "image_server.py", "server_v4.py")
}

Get-CimInstance Win32_Process | Where-Object { $_.Name -like "python*" } | ForEach-Object {
    $cmd = [string]$_.CommandLine
    foreach ($pat in $targets) {
        if ($cmd -and $cmd.Contains($pat)) {
            Write-Host "Stopping PID $($_.ProcessId): $pat" -ForegroundColor DarkYellow
            Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "Done." -ForegroundColor Green
