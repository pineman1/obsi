# Windows PowerShell 용 초기 설정 스크립트
# 사용법:  .\setup.ps1
# 실행 정책 오류 시 (한 번만):  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
# 이후 터미널을 새로 열 때마다:  .\.venv\Scripts\Activate.ps1
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$EmbedModel = if ($env:EMBED_MODEL) { $env:EMBED_MODEL } else { "bge-m3" }
$LlmModel   = if ($env:LLM_MODEL)   { $env:LLM_MODEL }   else { "qwen2.5:7b" }

Write-Host "==> [1/5] 가상환경 생성"
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { $pyCmd = "py"; $pyArgs = @("-3") } else { $pyCmd = "python"; $pyArgs = @() }
if (-not (Test-Path ".venv")) { & $pyCmd @pyArgs -m venv .venv }

Write-Host "==> [2/5] 가상환경 활성화"
. .\.venv\Scripts\Activate.ps1

Write-Host "==> [3/5] 패키지 일괄 설치"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

Write-Host "==> [4/5] 프로젝트 폴더 구조 생성"
New-Item -ItemType Directory -Force -Path src\dtwin, tests, data\index, docs, logs | Out-Null
New-Item -ItemType File -Force -Path src\dtwin\__init__.py | Out-Null
if (-not (Test-Path "config.yaml")) {
@'
vault_path: "C:/경로/내/옵시디언/볼트"
exclude_folders: ["22", "41", "42"]
ollama_host: "http://localhost:11434"
embed_model: "bge-m3"
llm_model: "qwen2.5:7b"
index_dir: "data/index"
'@ | Set-Content -Encoding UTF8 config.yaml
}
if (-not (Test-Path ".git")) {
    git init -q
    ".venv/`ndata/index/`n__pycache__/`n*.pyc`nlogs/" | Set-Content .gitignore
}

Write-Host "==> [5/5] Ollama 확인 및 모델 다운로드"
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    ollama pull $EmbedModel
    ollama pull $LlmModel
} else {
    Write-Host "!! Ollama 가 설치되어 있지 않습니다. https://ollama.com 에서 설치 후 실행하세요:"
    Write-Host "   ollama pull $EmbedModel ; ollama pull $LlmModel"
}

Write-Host "`n완료. 설치된 핵심 패키지 확인:"
python -c "import importlib
for m in ['numpy','ollama','frontmatter','pydantic','typer','rich','tiktoken','pandas','sklearn','fastapi','pytest']:
    try:
        importlib.import_module(m); print('  OK  ', m)
    except Exception as e:
        print('  FAIL', m, e)"
Write-Host "`n다음부터는: .\.venv\Scripts\Activate.ps1"
