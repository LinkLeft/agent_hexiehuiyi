param([string]$Question = '验证投研资料检索与补充检索流程')
$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw '请先按 README 建立独立 Python 环境。' }
Push-Location $PSScriptRoot
try {
    & $pythonPath -m research_agent demo --question $Question
    if ($LASTEXITCODE -ne 0) { throw '演示运行失败，请查看上方错误。' }
} finally { Pop-Location }
