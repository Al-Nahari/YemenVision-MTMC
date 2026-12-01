@echo off
:: =============================================================================
:: YemenVision MTMC — Master execution script for google-colab-cli (Windows)
:: Supports professional model development on large datasets (tens of GB)
:: =============================================================================

setlocal enabledelayedexpansion

set "NOTEBOOK=NoteBooks\YemenVision_MTMC_Giant_Colab_CLI.ipynb"
set "MODELS_DIR=models"
set "DATA_DIR=data"

echo ============================================================================
echo   YemenVision MTMC — Professional Model Training
echo   Execution via google-colab-cli
echo ============================================================================

:: Check if google-colab-cli is installed
where colab >nul 2>&1
if %errorlevel% neq 0 (
    echo Installing google-colab-cli...
    pip install google-colab-cli
)

echo.
echo Checking Colab authentication...
colab auth --status >nul 2>&1
if %errorlevel% neq 0 (
    echo Please authenticate with Google Colab:
    colab auth
)

:: Verify notebook exists
if not exist "%NOTEBOOK%" (
    echo ERROR: Notebook not found: %NOTEBOOK%
    exit /b 1
)

echo.
echo [OK] Notebook found: %NOTEBOOK%
echo [OK] Models directory: %MODELS_DIR%
echo [OK] Data directory: %DATA_DIR%

:: Set environment variables for Colab execution
set YV_DRIVE_ROOT=/content/drive/MyDrive/YemenVision_MTMC
set YV_LOCAL_WORK=/content/stage_work
set YV_DATA_ROOT=%YV_DRIVE_ROOT%/data
set YV_MODELS_OUT=%MODELS_DIR%
set YV_TIER=%YV_TIER:-XL%
set YV_FP16=%YV_FP16:-1%
set YV_RESUME=%YV_RESUME:-1%
set YV_PROMOTE=%YV_PROMOTE:-1%
set YV_MIN_REID_MAP=%YV_MIN_REID_MAP:-0.60%
set YV_MIN_VEH_TOP1=%YV_MIN_VEH_TOP1:-0.70%
set YV_MIN_PLATE_EXACT=%YV_MIN_PLATE_EXACT:-0.80%

echo.
echo Executing notebook via google-colab-cli...
echo   Notebook: %NOTEBOOK%
echo   Tier: %YV_TIER%
echo   FP16: %YV_FP16%
echo   Resume: %YV_RESUME%
echo   Promote: %YV_PROMOTE%
echo.

colab exec "%NOTEBOOK%"

echo.
echo ============================================================================
echo   Execution complete!
echo   Check Google Drive for results:
echo     %YV_DRIVE_ROOT%\runs\
echo     %YV_DRIVE_ROOT%\final_models\
echo ============================================================================

endlocal
