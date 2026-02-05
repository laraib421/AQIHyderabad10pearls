$env:PYTHONPATH="."
Write-Host "Starting AQI Prediction Pipeline Setup..."

if (!(Test-Path "models")) { New-Item -ItemType Directory -Path "models" }

Write-Host "1. Running Feature Engineering Pipeline..."
python src/features/pipeline.py
if ($LASTEXITCODE -ne 0) { Write-Error "Feature Pipeline Failed"; exit 1 }

Write-Host "2. Training Models & Generating Metrics..."
python src/models/train.py
if ($LASTEXITCODE -ne 0) { Write-Error "Model Training Failed"; exit 1 }

Write-Host "3. Launching Dashboard..."
streamlit run src/app/dashboard.py --server.port 8501
