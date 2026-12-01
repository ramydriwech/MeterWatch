param(
    [Parameter(Mandatory = $true)]
    [string]$AnalysisId,
    [string]$AnalysisUnitId = "seq_00000",
    [int]$AnalysisIteration = 1,
    [string]$OutputRoot = "data/processed",
    [string]$ComparisonId = "fusion_models_001",
    [string]$OllamaHost = "http://localhost:11434"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$python = Join-Path $repositoryRoot ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project Python environment not found: $python"
}

$comparisonRoot = Join-Path $OutputRoot "$AnalysisId/fusion_model_comparison/$ComparisonId"
$reportPath = Join-Path $comparisonRoot "comparison.json"
if (Test-Path -LiteralPath $reportPath) {
    throw "Comparison report already exists; use another -ComparisonId: $reportPath"
}
New-Item -ItemType Directory -Path $comparisonRoot -Force | Out-Null

$results = @()
foreach ($model in @("qwen3:4b-instruct", "qwen3:8b")) {
    $modelSlug = $model -replace '[^A-Za-z0-9._-]', '_'
    $memoryRoot = Join-Path $comparisonRoot "memory_$modelSlug"
    Write-Host "Running Fusion Agent with $model"
    $stdout = & $python -m meterwatch.fusion.tool run `
        --analysis-id $AnalysisId `
        --analysis-unit-id $AnalysisUnitId `
        --analysis-iteration $AnalysisIteration `
        --output-root $OutputRoot `
        --fusion-memory-root $memoryRoot `
        --backend ollama `
        --model $model `
        --ollama-host $OllamaHost 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        throw "Fusion Agent failed for ${model}: $stdout"
    }
    $run = $stdout | ConvertFrom-Json
    $output = Get-Content -LiteralPath $run.output_ref -Raw | ConvertFrom-Json
    $results += [ordered]@{
        model = $model
        json_valid = $true
        final_decision = if ($null -ne $output.final_result) { $output.final_result.label } else { $null }
        required_action = $output.phase2.required_action
        trigger_reasons = @($output.phase2.trigger_reasons)
        latency_seconds = $output.runtime.latency_seconds
        retry_count = $output.runtime.retry_count
        fallback_used = $output.runtime.fallback_used
        output_ref = $run.output_ref
        fusion_memory_root = $memoryRoot
    }
}

$report = [ordered]@{
    analysis_id = $AnalysisId
    analysis_unit_id = $AnalysisUnitId
    analysis_iteration = $AnalysisIteration
    models = $results
}
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $reportPath -Encoding utf8
$report | ConvertTo-Json -Depth 8
