@echo off
setlocal

set "SCRIPT_DIR=%~dp0"

if "%~1"=="" (
    python "%SCRIPT_DIR%run_dls_630.py" --dataset "%SCRIPT_DIR%KR810_Frozen630_MPDIK_Dataset_v5.0.0.zip" --output "%SCRIPT_DIR%KR810_DLS_V2_RESULTS_0p1mm_0p1deg"
) else (
    python "%SCRIPT_DIR%run_dls_630.py" %*
)

endlocal
