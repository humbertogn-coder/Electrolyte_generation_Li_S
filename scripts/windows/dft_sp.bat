@echo off
rem DFT single points: export ORCA inputs, import results, compare continua (Anaconda Prompt).
rem Usage:  scripts\windows\dft_sp.bat export RUN_DIR [RUN_DIR ...] --out DFT_DIR [--continuum ether^|dme^|gas]
rem         scripts\windows\dft_sp.bat import DFT_DIR
rem         scripts\windows\dft_sp.bat compare DFT_GAS DFT_ETHER DFT_DME
cd /d "%~dp0..\.."
call conda activate pace-s
if errorlevel 1 (
  echo Could not activate the conda environment pace-s.
  exit /b 1
)
set PYTHONPATH=%CD%\src;%PYTHONPATH%
python -m pace_s.solvation.dft_sp %*
