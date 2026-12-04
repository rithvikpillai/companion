@echo off
rem Build dist\drive.exe and dist\rise.exe (each = <name>.py --play, policy + scene bundled).
cd /d "%~dp0"
.venv\Scripts\python -m pip install pyinstaller
for %%n in (drive rise) do (
    .venv\Scripts\python -m PyInstaller --onefile --noconfirm --name %%n ^
        --add-data "scene.xml;." --add-data "%%n.pt;." ^
        --collect-all mujoco --collect-all glfw ^
        %%n.py
)
