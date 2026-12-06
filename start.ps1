# One-command launcher for StreamGuard (FastAPI :8000 + Next.js :3000)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "Starting StreamGuard Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $root -PassThru

Write-Host "Starting StreamGuard Frontend (http://127.0.0.1:3000)..." -ForegroundColor Green
$frontendProc = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory (Join-Path $root "frontend") -PassThru

Write-Host "StreamGuard is running! Press Enter to stop both servers..." -ForegroundColor Yellow
Read-Host | Out-Null

Stop-Process -Id $backendProc.Id -ErrorAction SilentlyContinue
Stop-Process -Id $frontendProc.Id -ErrorAction SilentlyContinue
