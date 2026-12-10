# Create and start the BioLLM Sinclair training scheduled task.
# Runs once on demand as seths, so it survives SSH disconnect.
$action = New-ScheduledTaskAction -Execute "D:\BioLLM\train_pc.bat"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 4)
$task = New-ScheduledTask -Action $action -Settings $settings
Register-ScheduledTask -TaskName "BioLLMTrain" -InputObject $task -User "seths" -Force | Out-Null
Start-ScheduledTask -TaskName "BioLLMTrain"
Write-Output "BioLLMTrain task started"
Get-ScheduledTask -TaskName "BioLLMTrain" | Select-Object -ExpandProperty State
