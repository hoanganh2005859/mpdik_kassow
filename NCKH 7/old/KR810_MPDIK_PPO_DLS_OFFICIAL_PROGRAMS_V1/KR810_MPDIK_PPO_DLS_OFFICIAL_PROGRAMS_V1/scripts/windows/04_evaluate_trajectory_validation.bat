@echo off
setlocal enabledelayedexpansion
rem MPDIK-PPO-DLS trajectory-tracking evaluation on the validation split (warm-start, requires
rem explicit authorization).
rem Usage: 04_evaluate_trajectory_validation.bat MODEL_ZIP [DATASET_ROOT]

call "%~dp0_env.bat"
set "MODEL=%~1"
if not "%~2"=="" set "DATASET_ROOT=%~2"

if "%MODEL%"=="" (
    echo [ERROR] Usage: 04_evaluate_trajectory_validation.bat MODEL_ZIP [DATASET_ROOT]
    exit /b 2
)
if "%DATASET_ROOT%"=="" (
    echo [ERROR] DATASET_ROOT not set and no default dataset found under evaluate_train\dataset_v2_kaggle\
    exit /b 2
)

set "OUTPUT=%RUN_ROOT%\eval_trajectory_validation"
echo model:         %MODEL%
echo output:        %OUTPUT%

pushd "%PROJECT_ROOT%"
"%PYTHON%" -m srpdik.cli.evaluate_mpdik_trajectory --dataset-root "%DATASET_ROOT%" --split validation --authorized-validation --mode mpdik_trained --model "%MODEL%" --output "%OUTPUT%"
if errorlevel 1 (
    echo [FAIL] trajectory validation evaluation failed.
    popd
    exit /b 1
)
echo [OK] results under %OUTPUT%\
popd
exit /b 0
