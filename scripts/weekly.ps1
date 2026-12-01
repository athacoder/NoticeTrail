# Weekly collection: fetch, parse, and log the per-app status.
# Register once (runs Sundays 10:00 if the laptop is on; catches up after a missed run):
#   $a = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PWD\scripts\weekly.ps1`""
#   $t = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday -At 10am
#   $s = New-ScheduledTaskSettingsSet -StartWhenAvailable
#   Register-ScheduledTask -TaskName "Noticetrail weekly" -Action $a -Trigger $t -Settings $s

# No "Stop" error preference: in Windows PowerShell 5.1 a native program's stderr line
# would then end the script. Exit codes are checked instead.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
# Packaged (MSIX) apps that run the install redirect writes under AppData\Local to a private
# store Task Scheduler cannot see, so browsers live outside AppData when this folder exists:
#   $env:PLAYWRIGHT_BROWSERS_PATH = "$env:USERPROFILE\.ms-playwright"; python -m playwright install chromium
$browsers = Join-Path $env:USERPROFILE ".ms-playwright"
if (Test-Path $browsers) { $env:PLAYWRIGHT_BROWSERS_PATH = $browsers }
$exe = Join-Path $root ".venv\Scripts\noticetrail.exe"
$log = Join-Path $root ("data\weekly-" + (Get-Date -Format "yyyy-MM-dd") + ".log")

foreach ($step in @("collect", "parse")) {
    & $exe $step *>> $log
    if ($LASTEXITCODE -ne 0) {
        Add-Content $log "FAILED: $step exited $LASTEXITCODE"
        exit $LASTEXITCODE
    }
}
& $exe status -v *>> $log
