@echo off
rem Shared setup for every scripts\windows\*_mpdik*.bat script. Not run directly.
rem Resolves the project root from this script's own location, picks the venv Python if one
rem exists, and defaults DATASET_ROOT to the unpacked KR810_Dataset_v2_TrainEval under
rem evaluate_train\dataset_v2_kaggle\ if the caller did not set it. Never hard-codes a Kaggle
rem path.

set "SCRIPT_DIR=%~dp0"
set "PROJECT_ROOT=%SCRIPT_DIR%..\.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"

if exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" (
    set "PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

if "%DATASET_ROOT%"=="" (
    if exist "%PROJECT_ROOT%\evaluate_train\dataset_v2_kaggle\KR810_Dataset_v2_TrainEval\VERSION" (
        set "DATASET_ROOT=%PROJECT_ROOT%\evaluate_train\dataset_v2_kaggle\KR810_Dataset_v2_TrainEval"
    )
)

if "%RUN_ROOT%"=="" set "RUN_ROOT=%PROJECT_ROOT%\runs\mpdik"

echo method:        MPDIK-PPO-DLS
echo project root:  %PROJECT_ROOT%
echo python:        %PYTHON%
echo dataset root:  %DATASET_ROOT%
echo run root:      %RUN_ROOT%
