@echo off
setlocal enabledelayedexpansion

:: call folder locations
call "/Volumes/lexplore_hd/scripts/input_batch.bat"


:: execute script
%pythonenv% %script% 


:: push new plots
cd  plot_output_folder
git add --all
git commit -m "Auto Upload"
git push

