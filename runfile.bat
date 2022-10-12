@echo off
setlocal enabledelayedexpansion

cd "C:\Users\Seatronic 1147\Documents\Data_Lexplore\git\automatic-data-verification"

:: call folder locations
call "scripts/input_batch.bat"

:: execute script
%pythonenv% %script% 

:: push new plots
git add --all
git commit -m "Auto Upload"
git push

