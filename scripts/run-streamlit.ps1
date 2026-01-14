param(
    [int]$Port = 8502
)

# Activate venv if present
$activate = Join-Path -Path "$PSScriptRoot\.." -ChildPath ".venv\Scripts\Activate.ps1"
if (Test-Path $activate) {
    & $activate
}

# Set port env var and run streamlit
$env:PORT = $Port
Write-Host "Starting Streamlit on port $Port..."
streamlit run src/streamlit_app.py --server.port $Port --server.address 0.0.0.0