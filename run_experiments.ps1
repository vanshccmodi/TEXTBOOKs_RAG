# Master Run Script for Deep RAG Experiments
$venv_python = ".\venv\Scripts\python.exe"

if (!(Test-Path $venv_python)) {
    Write-Host "Virtual environment not found!" -ForegroundColor Red
    exit
}

# 1. Clean previous eval data
if (Test-Path "chunks_for_eval") {
    Write-Host "Cleaning old chunks..." -ForegroundColor Gray
    Remove-Item -Path "chunks_for_eval" -Recurse -Force
}
New-Item -ItemType Directory -Path "chunks_for_eval" -Force | Out-Null

Write-Host "`n" + ("#" * 40) -ForegroundColor Cyan
Write-Host "   STARTING DEEP CHUNKING EXPERIMENTS" -ForegroundColor Cyan
Write-Host ("#" * 40) + "`n" -ForegroundColor Cyan

$approaches = @(
    "approach_structure_aware.py",
    "approach_unstructured_semantic.py",
    "approach_unstructured_tesseract.py",
    "approach_optimized_rag.py"
)

foreach ($script in $approaches) {
    Write-Host "PROCESS START: $script" -ForegroundColor Yellow
    & $venv_python $script
    if ($LASTEXITCODE -ne 0) {
        Write-Host "CRITICAL ERROR: $script failed with code $LASTEXITCODE" -ForegroundColor Red
    }
    Write-Host "-------------------------------------------"
}

Write-Host "`n" + ("#" * 40) -ForegroundColor Cyan
Write-Host "   STARTING EMBEDDING COMBO BENCHMARK" -ForegroundColor Cyan
Write-Host ("#" * 40) + "`n" -ForegroundColor Cyan

& $venv_python benchmark_embeddings.py

Write-Host "`n" + ("=" * 40) -ForegroundColor Green
Write-Host "   ALL EXPERIMENTS COMPLETE!" -ForegroundColor Green
Write-Host "   Run 'mlflow ui' to see full comparison." -ForegroundColor Green
Write-Host ("=" * 40) + "`n" -ForegroundColor Green
