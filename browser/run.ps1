# Run from the repository root. All generated files stay in the ignored work tree.
param([switch]$Full)
$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath 'browser/export.py')) {throw 'Start at the repository root.'}

function Invoke-LabCommand {
    $tool = $args[0]
    $arguments = $args[1..($args.Count - 1)]
    & $tool @arguments
    if ($LASTEXITCODE) {throw "Command failed: $($args[0])"}
}

$originalPythonPath = $env:PYTHONPATH
try {
    Invoke-LabCommand uv sync --locked --extra dev
    $tools = New-Item -ItemType Directory -Force -Path 'work/browser-tools'
    Copy-Item -LiteralPath 'browser/package.json','browser/package-lock.json' -Destination $tools.FullName
    Invoke-LabCommand npm ci --prefix $tools.FullName --ignore-scripts --no-audit --no-fund
    Invoke-LabCommand uv pip install --python .venv/Scripts/python.exe --target work/browser-deps --no-deps onnx==1.24.0
    $env:PYTHONPATH = (Resolve-Path work/browser-deps).Path
    Invoke-LabCommand uv run --locked python browser/export.py
    Invoke-LabCommand uv run --locked python browser/noise.py
    $options = @()
    if ($Full) { $options += '--full' }
    Invoke-LabCommand uv run --locked python browser/references.py @options
    Invoke-LabCommand node browser/check.mjs @options
    Invoke-LabCommand node browser/interface.mjs
} finally {
    $env:PYTHONPATH = $originalPythonPath
}
