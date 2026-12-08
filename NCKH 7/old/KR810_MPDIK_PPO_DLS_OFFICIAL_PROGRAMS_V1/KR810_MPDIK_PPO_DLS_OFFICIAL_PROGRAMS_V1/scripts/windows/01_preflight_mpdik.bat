@echo off
setlocal enabledelayedexpansion
rem MPDIK-PPO-DLS preflight: DLS regression + full MPDIK test suite + config/dataset dry run.
rem Usage: 01_preflight_mpdik.bat [DATASET_ROOT]
rem Stops at the first failure (errorlevel != 0).

call "%~dp0_env.bat"
if not "%~1"=="" set "DATASET_ROOT=%~1"

if "%DATASET_ROOT%"=="" (
    echo [ERROR] DATASET_ROOT not set and no default dataset found under evaluate_train\dataset_v2_kaggle\
    echo         Pass it as an argument or set the DATASET_ROOT environment variable.
    exit /b 2
)

pushd "%PROJECT_ROOT%"

echo.
echo == 1/3: DLS regression (must stay bit-for-bit pinned) ==
"%PYTHON%" -m pytest -q tests\test_dls_regression.py
if errorlevel 1 goto :fail

echo.
echo == 2/3: MPDIK unit test suite ==
set "SRPDIK_DATASET_ROOT=%DATASET_ROOT%"
"%PYTHON%" -m pytest -q tests\test_mpdik_action_absolute.py tests\test_mpdik_observation_18d.py tests\test_mpdik_reward_paper.py tests\test_mpdik_step_order.py tests\test_mpdik_point_ik_env.py tests\test_mpdik_trajectory_env.py tests\test_mpdik_flag_semantics.py tests\test_mpdik_checkpoint_compatibility.py tests\test_mpdik_config.py
if errorlevel 1 goto :fail

echo.
echo == 3/3: config + dataset dry run ==
"%PYTHON%" -m srpdik.cli.train_mpdik --dataset-root "%DATASET_ROOT%" --config configs\mpdik_ppo_paper.json --output "%RUN_ROOT%\preflight" --dry-run
if errorlevel 1 goto :fail

echo.
echo [OK] MPDIK preflight passed.
popd
exit /b 0

:fail
echo.
echo [FAIL] MPDIK preflight failed -- see the output above.
popd
exit /b 1
