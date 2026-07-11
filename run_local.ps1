# Activate virtual environment
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $scriptPath

# Ensure .env exists
if (!(Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Created .env from .env.example. Please add your GOOGLE_API_KEY to it." -ForegroundColor Yellow
}

Write-Host "Starting FastAPI Backend..." -ForegroundColor Green
Start-Process -FilePath ".\venv\Scripts\python.exe" -ArgumentList "-m uvicorn api:app --host 127.0.0.1 --port 8000" -NoNewWindow

Write-Host "Starting Streamlit UI..." -ForegroundColor Green
Start-Process -FilePath ".\venv\Scripts\streamlit.exe" -ArgumentList "run app.py --server.port 8501" 

Write-Host "Both services are starting. Streamlit should open in your browser shortly." -ForegroundColor Cyan
