@echo off
setlocal enabledelayedexpansion

:: call folder locations
call "/Volumes/lexplore_hd/scripts/input_batch.bat"


:: pull new data if necessary
git pull tchain_folder
git pull ctd_folder
git pull pp_mooring_folder
git pull thetis_folder
git pull idronaut_folder


:: execute script
%pythonenv% %script% 


:: push new plots
cd  plot_output_folder
git add --all
git commit -m "Auto Upload"
git push

