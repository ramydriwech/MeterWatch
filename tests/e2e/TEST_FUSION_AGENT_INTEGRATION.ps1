param(
    [string]$AnalysisId = "rag_e2e_adapter_log_001",
    [string]$AnalysisUnitId = "seq_00000",
    [int]$AnalysisIteration = 1,
    [string]$OutputRoot = "data/processed",
    [string]$FusionMemoryRoot = "data/processed/fusion_memory_integration_001",
    [string]$Model = "qwen3:8b",
    [string]$OllamaHost = "http://localhost:11434"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
Push-Location $repositoryRoot
try {
    $python = Join-Path $repositoryRoot ".venv/Scripts/python.exe"
    $analysisDir = Join-Path $OutputRoot $AnalysisId
    $statePath = Join-Path $analysisDir "shared_memory/analysis_state.json"
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Project Python environment not found: $python"
    }
    if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) {
        throw "Shared Memory state not found: $statePath"
    }

    function Invoke-ProjectPython([string[]]$CommandArgs) {
        $output = & $python @CommandArgs 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) {
            throw "Python command failed: $($CommandArgs -join ' ')`n$output"
        }
        return $output
    }

    function Get-StateHash {
        return (Get-FileHash -LiteralPath $statePath -Algorithm SHA256).Hash
    }

    function Get-GlobalJournalSnapshot {
        $result = [ordered]@{}
        foreach ($name in @("artifacts_index.jsonl", "events.jsonl", "tool_runs.jsonl", "errors.jsonl")) {
            $path = Join-Path $analysisDir "shared_memory/$name"
            $result[$name] = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
        }
        return $result | ConvertTo-Json -Compress
    }

    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $log = $state.logs.$AnalysisUnitId
    if ($null -eq $log) {
        throw "Log unit not found in Shared Memory: $AnalysisUnitId"
    }
    $iteration = @($log.iterations | Where-Object { $_.iteration -eq $AnalysisIteration })
    if ($iteration.Count -ne 1) {
        throw "RAG iteration not found: $AnalysisUnitId iteration $AnalysisIteration"
    }
    foreach ($stage in @("query_builder", "knowledge_agent", "detector", "llm_as_judge")) {
        if ($iteration[0].rag.$stage.status -ne "completed") {
            throw "Required RAG stage is not completed: $stage"
        }
    }

    if ($iteration[0].dl.status -ne "completed") {
        Write-Host "Preparing the single DL sequence $AnalysisUnitId"
        $allUnits = Join-Path $analysisDir "shared/analysis_units.jsonl"
        $selected = Get-Content -LiteralPath $allUnits -TotalCount 1
        $selectedPayload = $selected | ConvertFrom-Json
        if ($selectedPayload.analysis_unit_id -ne $AnalysisUnitId) {
            throw "The first AnalysisUnit is not $AnalysisUnitId"
        }
        $selectionDir = Join-Path $analysisDir "fusion_dl_selection"
        New-Item -ItemType Directory -Path $selectionDir -Force | Out-Null
        $selectedUnits = Join-Path $selectionDir "analysis_units_$AnalysisUnitId.jsonl"
        [IO.File]::WriteAllText(
            $selectedUnits,
            $selected + [Environment]::NewLine,
            [Text.UTF8Encoding]::new($false)
        )

        Invoke-ProjectPython @(
            "-m", "meterwatch.detection.dl_preprocessing.tool", "run",
            "--analysis-id", $AnalysisId,
            "--output-root", $OutputRoot,
            "--artifacts-dir", "models/dl_preprocessing",
            "--analysis-units-path", $selectedUnits
        ) | Out-Null
        $preprocessingReport = Join-Path $analysisDir "dl/dl_preprocessing_report.json"
        Invoke-ProjectPython @(
            "-m", "meterwatch.memory.adapter", "register-tool-result",
            "--analysis-id", $AnalysisId,
            "--output-root", $OutputRoot,
            "--tool-name", "dl_preprocessing",
            "--output-ref", $preprocessingReport,
            "--status", "success"
        ) | Out-Null

        Invoke-ProjectPython @(
            "-m", "meterwatch.detection.dl_detection.tool", "run",
            "--analysis-id", $AnalysisId,
            "--output-root", $OutputRoot,
            "--iteration", "$AnalysisIteration"
        ) | Out-Null
        $detectionReport = Join-Path $analysisDir "dl/detection/dl_detection_report.json"
        Invoke-ProjectPython @(
            "-m", "meterwatch.memory.adapter", "register-tool-result",
            "--analysis-id", $AnalysisId,
            "--output-root", $OutputRoot,
            "--tool-name", "dl_detection",
            "--output-ref", $detectionReport,
            "--status", "success",
            "--analysis-unit-id", $AnalysisUnitId,
            "--unit-type", "log",
            "--iteration", "$AnalysisIteration",
            "--phase", "phase1"
        ) | Out-Null
    }

    $stateHashBeforeFusion = Get-StateHash
    $journalsBeforeFusion = Get-GlobalJournalSnapshot
    Write-Host "Running Fusion Agent with $Model"
    $fusionStdout = Invoke-ProjectPython @(
        "-m", "meterwatch.fusion.tool", "run",
        "--analysis-id", $AnalysisId,
        "--analysis-unit-id", $AnalysisUnitId,
        "--analysis-iteration", "$AnalysisIteration",
        "--output-root", $OutputRoot,
        "--fusion-memory-root", $FusionMemoryRoot,
        "--backend", "ollama",
        "--model", $Model,
        "--ollama-host", $OllamaHost
    )
    $fusionRun = $fusionStdout | ConvertFrom-Json
    $stateHashAfterFusion = Get-StateHash
    if ($stateHashAfterFusion -ne $stateHashBeforeFusion) {
        throw "Fusion Agent modified global analysis_state.json"
    }
    if ((Get-GlobalJournalSnapshot) -ne $journalsBeforeFusion) {
        throw "Fusion Agent modified global Shared Memory journals instead of local Fusion journals"
    }

    $fusionOutput = Get-Content -LiteralPath $fusionRun.output_ref -Raw | ConvertFrom-Json
    $adapterStdout = Invoke-ProjectPython @(
        "-m", "meterwatch.memory.adapter", "register-tool-result",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--tool-name", "Fusion_Agent",
        "--output-ref", $fusionRun.output_ref,
        "--status", "success",
        "--analysis-unit-id", $AnalysisUnitId,
        "--unit-type", "log",
        "--iteration", "$AnalysisIteration",
        "--phase", "phase1"
    )
    $stateHashAfterAdapter = Get-StateHash
    if ($stateHashAfterAdapter -eq $stateHashAfterFusion) {
        throw "Shared Memory Adapter did not update analysis_state.json"
    }
    if ((Get-GlobalJournalSnapshot) -ne $journalsBeforeFusion) {
        throw "Shared Memory Adapter duplicated Fusion local journals"
    }

    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.analysis_state.tool", "validate",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot
    ) | Out-Null

    $updated = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $updatedIteration = @($updated.logs.$AnalysisUnitId.iterations | Where-Object { $_.iteration -eq $AnalysisIteration })[0]
    if ($updatedIteration.fusion.status -ne "completed") {
        throw "Fusion stage was not completed in Shared Memory"
    }
    if (-not $fusionOutput.phase2.required -and $null -eq $updated.logs.$AnalysisUnitId.final_result) {
        throw "Final Fusion output was not routed to logs[unit].final_result"
    }

    $localDir = Join-Path $FusionMemoryRoot "$AnalysisId/$AnalysisUnitId"
    foreach ($name in @("analysis_state_seq.json", "artifacts_index.jsonl", "events.jsonl", "tool_runs.jsonl", "errors.jsonl")) {
        if (-not (Test-Path -LiteralPath (Join-Path $localDir $name) -PathType Leaf)) {
            throw "Fusion local memory file is missing: $name"
        }
    }

    [ordered]@{
        status = "success"
        analysis_id = $AnalysisId
        analysis_unit_id = $AnalysisUnitId
        model = $Model
        fusion_output_ref = $fusionRun.output_ref
        fusion_memory = $localDir
        phase2_required = $fusionOutput.phase2.required
        required_action = $fusionOutput.phase2.required_action
        final_label = if ($null -ne $fusionOutput.final_result) { $fusionOutput.final_result.label } else { $null }
        hashes = [ordered]@{
            before_fusion = $stateHashBeforeFusion
            after_fusion = $stateHashAfterFusion
            after_adapter = $stateHashAfterAdapter
        }
        adapter = $adapterStdout | ConvertFrom-Json
        validator = "PASS"
    } | ConvertTo-Json -Depth 8
}
finally {
    Pop-Location
}
