Write-Host "[1/4] 创建虚拟环境"
python -m venv .venv

Write-Host "[2/4] 激活虚拟环境"
.\.venv\Scripts\Activate.ps1

Write-Host "[3/4] 安装依赖"
pip install -e .

Write-Host "[4/4] 提示: 请确保 Ollama 已安装并拉取模型"
Write-Host "ollama pull qwen3.5:4b"
Write-Host "ollama pull nomic-embed-text"
