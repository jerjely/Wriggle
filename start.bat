@echo off
REM ==========================================================
REM  Wriggle - start from source (Windows, Miniconda/Anaconda)
REM  Uses the conda environment "wormtrack" made by install.bat.
REM  env_name.txt (one line: env name) overrides the name.
REM ==========================================================
setlocal
cd /d "%~dp0"
set ENV_NAME=wormtrack
if exist "%~dp0env_name.txt" set /p ENV_NAME=<"%~dp0env_name.txt"

REM Find conda even when it is not on the PATH (double-click from Explorer).
set "CONDA_BAT="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\Anaconda3" "C:\ProgramData\Miniconda3") do (
    if not defined CONDA_BAT if exist "%%~D\condabin\conda.bat" set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT (
    where conda >nul 2>nul && set "CONDA_BAT=conda"
)
if not defined CONDA_BAT (
    echo Could not find Anaconda / Miniconda. Install Miniconda, then run install.bat.
    pause
    exit /b 1
)
call "%CONDA_BAT%" activate %ENV_NAME%
if errorlevel 1 (
    echo The conda environment "%ENV_NAME%" does not exist on this computer. Run install.bat first.
    pause
    exit /b 1
)
python -m wormtrack %*
if errorlevel 1 pause
