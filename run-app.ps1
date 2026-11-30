# Start the Isda yarn? app on http://127.0.0.1:7860 (needs uv: winget install astral-sh.uv)
Set-Location -Path $PSScriptRoot
uv run --no-project --python 3.12 --with-requirements requirements-cpu.txt python app/app.py
