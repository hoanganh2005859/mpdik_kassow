@echo off
setlocal enabledelayedexpansion
rem Official MPDIK-PPO-DLS 600K training run (Point-IK, development split, seed 11).
rem Usage: 02_train_mpdik_600k.bat [DATASET_ROOT] [SEED]

call "%~dp0_env.bat"
if not "%~1"=="" set "DATASET_ROOT=%~1"
set "SEED=%~2"
if "%SEED%"=="" set "SEED=11"

if "%DATASET_ROOT%"=="" (
    echo [ERROR] DATASET_ROOT not set and no default dataset found under evaluate_train\dataset_v2_kaggle\
    exit /b 2
)

set "OUTPUT=%RUN_ROOT%\train_600k_seed%SEED%"
echo seed:          %SEED%
echo config:        configs\mpdik_train_600k.json
echo output:        %OUTPUT%

pushd "%PROJECT_ROOT%"
"%PYTHON%" -m srpdik.cli.train_mpdik --dataset-root "%DATASET_ROOT%" --config configs\mpdik_train_600k.json --output "%OUTPUT%" --seed %SEED%
if errorlevel 1 (
    echo [FAIL] MPDIK 600K training failed.
    popd
    exit /b 1
)
echo [OK] training complete. Model + manifest under %OUTPUT%\models\
popd
exit /b 0
