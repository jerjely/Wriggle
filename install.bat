@echo off
REM ==========================================================
REM  Wriggle - install from source (Windows, Miniconda/Anaconda)
REM  Creates the conda environment "wormtrack" and installs the
REM  packages. Run once. Re-running updates the packages.
REM ==========================================================
setlocal
cd /d "%~dp0"
set ENV_NAME=wormtrack

set "CONDA_BAT="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\Anaconda3" "C:\ProgramData\Miniconda3") do (
    if not defined CONDA_BAT if exist "%%~D\condabin\conda.bat" set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT (
    where conda >nul 2>nul && set "CONDA_BAT=conda"
)
if not defined CONDA_BAT (
    echo Conda was not found. Install Miniconda from https://www.anaconda.com/download/success and run this again.
    pause
    exit /b 1
)

call "%CONDA_BAT%" env list | findstr /B /C:"%ENV_NAME% " >nul
if errorlevel 1 (
    echo Creating conda environment %ENV_NAME% ...
    call "%CONDA_BAT%" create -y -n %ENV_NAME% python=3.11
    if errorlevel 1 goto :fail
)
call "%CONDA_BAT%" activate %ENV_NAME%
if errorlevel 1 goto :fail

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 goto :fail
python -c "import numpy, scipy, skimage, cv2, PySide6, pyqtgraph" || goto :fail

echo.
echo Installed. Start the program with start.bat
echo.
echo NVIDIA graphics card? For fast tracking and for training on this computer, install the CUDA build
echo of PyTorch into the environment "wormtrack": choose it at https://pytorch.org/get-started/locally/
echo and run the pip line it gives after "conda activate wormtrack".
pause
exit /b 0

:fail
echo Installation failed.
pause
exit /b 1
