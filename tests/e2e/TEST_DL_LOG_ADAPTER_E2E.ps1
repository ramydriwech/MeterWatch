param(
    [string]$AnalysisId = "dl_e2e_adapter_log_001",
    [string]$OutputRoot = "data/processed",
    [string]$RawJson = "data/raw/MTR1030712345671_MX100_VOLTA 1.json"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
Push-Location $repositoryRoot
try {
    $python = Join-Path $repositoryRoot ".venv/Scripts/python.exe"
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python environment not found: $python"
    }
    if (-not (Test-Path -LiteralPath $RawJson -PathType Leaf)) {
        throw "Raw input not found: $RawJson"
    }

    $analysisDir = Join-Path $OutputRoot $AnalysisId
    if (Test-Path -LiteralPath $analysisDir) {
        throw "Analysis already exists; use a new -AnalysisId: $analysisDir"
    }

    function Invoke-ProjectPython([string[]]$CommandArgs) {
        & $python @CommandArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Python command failed with exit code ${LASTEXITCODE}: $($CommandArgs -join ' ')"
        }
    }

    function Get-StateHash {
        $statePath = Join-Path $analysisDir "shared_memory/analysis_state.json"
        return (Get-FileHash -LiteralPath $statePath -Algorithm SHA256).Hash
    }

    function Get-JournalSnapshot {
        $snapshot = [ordered]@{}
        foreach ($name in @("artifacts_index.jsonl", "events.jsonl", "tool_runs.jsonl", "errors.jsonl")) {
            $path = Join-Path $analysisDir "shared_memory/$name"
            $snapshot[$name] = if (Test-Path -LiteralPath $path) {
                (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
            } else {
                $null
            }
        }
        return ($snapshot | ConvertTo-Json -Compress)
    }

    Write-Host "[1/8] Initializing Shared Memory: $AnalysisId"
    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.analysis_state.tool", "init",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--product", "volta",
        "--meter-id", "MTR1030712345671",
        "--meter-type", "MX100",
        "--input-file", $RawJson,
        "--goal", "E2E DL single-sequence validation via Shared Memory Adapter"
    )
    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.analysis_state.tool", "validate",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot
    )

    Write-Host "[2/8] Canonical_Event_Builder"
    Invoke-ProjectPython @(
        "-m", "meterwatch.ingestion.canonical_events.tool", "run",
        "--input-json", $RawJson,
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot
    )
    $canonicalReport = Join-Path $analysisDir "shared/canonicalization_report.json"
    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.adapter", "register-tool-result",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--tool-name", "canonical_event_builder",
        "--output-ref", $canonicalReport,
        "--status", "success"
    )

    Write-Host "[3/8] Sequence_Builder"
    Invoke-ProjectPython @(
        "-m", "meterwatch.ingestion.sequences.tool", "run",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot
    )
    $sequenceReport = Join-Path $analysisDir "shared/sequence_build_report.json"
    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.adapter", "register-tool-result",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--tool-name", "sequence_builder",
        "--output-ref", $sequenceReport,
        "--status", "success"
    )

    $allUnits = Join-Path $analysisDir "shared/analysis_units.jsonl"
    $firstUnit = Get-Content -LiteralPath $allUnits -TotalCount 1
    $firstUnitPayload = $firstUnit | ConvertFrom-Json
    if ($firstUnitPayload.analysis_unit_id -ne "seq_00000") {
        throw "First AnalysisUnit is not seq_00000: $($firstUnitPayload.analysis_unit_id)"
    }
    $selectionDir = Join-Path $analysisDir "dl_selection"
    New-Item -ItemType Directory -Path $selectionDir -Force | Out-Null
    $selectedUnits = Join-Path $selectionDir "analysis_units_seq_00000.jsonl"
    [IO.File]::WriteAllText(
        $selectedUnits,
        $firstUnit + [Environment]::NewLine,
        [Text.UTF8Encoding]::new($false)
    )

    Write-Host "[4/8] DL_Preprocessing restricted to seq_00000"
    $dlPreHashBefore = Get-StateHash
    $dlPreJournalsBefore = Get-JournalSnapshot
    Invoke-ProjectPython @(
        "-m", "meterwatch.detection.dl_preprocessing.tool", "run",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--artifacts-dir", "models/dl_preprocessing",
        "--analysis-units-path", $selectedUnits
    )
    $dlPreHashAfterTool = Get-StateHash
    if ($dlPreHashAfterTool -ne $dlPreHashBefore) {
        throw "DL_Preprocessing modified analysis_state.json"
    }
    $dlPreReport = Join-Path $analysisDir "dl/dl_preprocessing_report.json"
    $dlPrePayload = Get-Content -LiteralPath $dlPreReport -Raw | ConvertFrom-Json
    if ($dlPrePayload.sequence_alignment.sequence_count -ne 1) {
        throw "DL_Preprocessing produced $($dlPrePayload.sequence_alignment.sequence_count) sequences instead of 1"
    }

    Write-Host "[5/8] Shared Memory Adapter after DL_Preprocessing"
    $dlPreJournalsAfterTool = Get-JournalSnapshot
    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.adapter", "register-tool-result",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--tool-name", "dl_preprocessing",
        "--output-ref", $dlPreReport,
        "--status", "success"
    )
    $dlPreHashAfterAdapter = Get-StateHash
    if ($dlPreHashAfterAdapter -eq $dlPreHashAfterTool) {
        throw "Adapter did not update analysis_state.json after DL_Preprocessing"
    }
    if ((Get-JournalSnapshot) -ne $dlPreJournalsAfterTool) {
        throw "Adapter modified external journals after DL_Preprocessing"
    }

    Write-Host "[6/8] DL_Detection restricted to seq_00000"
    $dlDetectionHashBefore = Get-StateHash
    Invoke-ProjectPython @(
        "-m", "meterwatch.detection.dl_detection.tool", "run",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--iteration", "1"
    )
    $dlDetectionHashAfterTool = Get-StateHash
    if ($dlDetectionHashAfterTool -ne $dlDetectionHashBefore) {
        throw "DL_Detection modified analysis_state.json"
    }
    $dlDetectionReport = Join-Path $analysisDir "dl/detection/dl_detection_report.json"
    $primaryResults = Join-Path $analysisDir "dl/detection/dl_detection_results.jsonl"
    $detectionRows = @(Get-Content -LiteralPath $primaryResults | Where-Object { $_.Trim() })
    if ($detectionRows.Count -ne 1) {
        throw "DL_Detection produced $($detectionRows.Count) results instead of 1"
    }
    $detectedUnit = $detectionRows[0] | ConvertFrom-Json
    if ($detectedUnit.analysis_unit_id -ne "seq_00000") {
        throw "DL_Detection processed unexpected unit: $($detectedUnit.analysis_unit_id)"
    }

    Write-Host "[7/8] Shared Memory Adapter after DL_Detection"
    $dlDetectionJournalsAfterTool = Get-JournalSnapshot
    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.adapter", "register-tool-result",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot,
        "--tool-name", "dl_detection",
        "--output-ref", $dlDetectionReport,
        "--status", "success",
        "--analysis-unit-id", "seq_00000",
        "--unit-type", "log",
        "--iteration", "1",
        "--phase", "phase1"
    )
    $dlDetectionHashAfterAdapter = Get-StateHash
    if ($dlDetectionHashAfterAdapter -eq $dlDetectionHashAfterTool) {
        throw "Adapter did not update analysis_state.json after DL_Detection"
    }
    if ((Get-JournalSnapshot) -ne $dlDetectionJournalsAfterTool) {
        throw "Adapter modified external journals after DL_Detection"
    }

    Write-Host "[8/8] Final Shared Memory validation"
    Invoke-ProjectPython @(
        "-m", "meterwatch.memory.analysis_state.tool", "validate",
        "--analysis-id", $AnalysisId,
        "--output-root", $OutputRoot
    )
    $statePath = Join-Path $analysisDir "shared_memory/analysis_state.json"
    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    if ($state.preprocessing.dl.status -ne "completed") {
        throw "preprocessing.dl is not completed"
    }
    $selectedLog = $state.logs.seq_00000
    $selectedIteration = @($selectedLog.iterations | Where-Object { $_.iteration -eq 1 })
    if ($selectedIteration.Count -ne 1 -or $selectedIteration[0].dl.status -ne "completed") {
        throw "logs.seq_00000.iterations[1].dl is not completed"
    }
    $completedDlUnits = 0
    foreach ($property in $state.logs.PSObject.Properties) {
        foreach ($item in @($property.Value.iterations)) {
            if ($item.dl.status -eq "completed") {
                $completedDlUnits += 1
            }
        }
    }
    if ($completedDlUnits -ne 1) {
        throw "Expected exactly one completed DL unit, found $completedDlUnits"
    }
    foreach ($property in $state.non_logs.PSObject.Properties) {
        foreach ($item in @($property.Value.iterations)) {
            if ($item.PSObject.Properties.Name -contains "dl") {
                throw "Forbidden DL branch found under non_logs.$($property.Name)"
            }
        }
    }

    [ordered]@{
        status = "success"
        analysis_id = $AnalysisId
        analysis_unit_id = "seq_00000"
        canonical_report = $canonicalReport
        sequence_report = $sequenceReport
        dl_preprocessing_report = $dlPreReport
        dl_detection_report = $dlDetectionReport
        dl_detection_primary_results = $primaryResults
        state_path = $statePath
        hashes = [ordered]@{
            dl_preprocessing_before = $dlPreHashBefore
            dl_preprocessing_after_tool = $dlPreHashAfterTool
            dl_preprocessing_after_adapter = $dlPreHashAfterAdapter
            dl_detection_before = $dlDetectionHashBefore
            dl_detection_after_tool = $dlDetectionHashAfterTool
            dl_detection_after_adapter = $dlDetectionHashAfterAdapter
        }
        journals_before_dl_preprocessing = $dlPreJournalsBefore | ConvertFrom-Json
        completed_dl_unit_count = $completedDlUnits
    } | ConvertTo-Json -Depth 6
}
finally {
    Pop-Location
}
