@echo off
setlocal enabledelayedexpansion
rem Build dist\KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1.zip: manifest, SHA256SUMS.txt, then the
rem ZIP itself. Run 01_preflight_mpdik.bat first -- this script does not train or evaluate.

call "%~dp0_env.bat"

pushd "%PROJECT_ROOT%"
"%PYTHON%" scripts\build_mpdik_package.py
if errorlevel 1 (
    echo [FAIL] package build failed.
    popd
    exit /b 1
)
echo [OK] package built. See dist\KR810_MPDIK_PPO_DLS_OFFICIAL_PROGRAMS_V1.zip and its .sha256 file.
popd
exit /b 0
