$projectRoot = Split-Path -Parent $PSScriptRoot
$originalLocation = Get-Location

try {
    Set-Location -LiteralPath $projectRoot

    $packages = @(
        "simstack",
        "molecular_qm_models",
        "molecular_qm_util",
        "molecular_qm_psi4",
        "molecular_qm_dftb"
    )

    foreach ($package in $packages) {
        Write-Host "Upgrade $package"
        uv lock --upgrade-package $package
        if ($LASTEXITCODE -ne 0) {
            throw "uv lock --upgrade-package $package failed with exit code $LASTEXITCODE."
        }
    }

    Write-Host "Sync environment"
    uv sync --locked
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync --locked failed with exit code $LASTEXITCODE."
    }

    Write-Host "Generate model table"
    uv run --locked create_model_table --dir molecular_qm_search
    if ($LASTEXITCODE -ne 0) {
        throw "Model table generation failed with exit code $LASTEXITCODE."
    }

    Write-Host "Generate node table"
    uv run --locked create_node_table --dir molecular_qm_search
    if ($LASTEXITCODE -ne 0) {
        throw "Node table generation failed with exit code $LASTEXITCODE."
    }
}
finally {
    Set-Location -LiteralPath $originalLocation.Path
}