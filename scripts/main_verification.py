#!/usr/bin/env python
# coding: utf-8
import numpy as np
import xarray as xr
import netCDF4
import os
import datetime
import matplotlib.pyplot as plt
from matplotlib import cm
import shutil
from datetime import datetime, timedelta
import glob
import datetime as dt
from os import path
import fsspec
import json
import sys
import yaml

from functions_verification import *

today = datetime.today()
today_string = datetime.today().strftime('%Y%m%d')
today_string2 = datetime.today().strftime('%Y-%m-%d')

startyear = 2018
endyear = today.year

with open(f"{os.path.dirname(sys.argv[0])}/input_python.yaml", newline='') as f:
    directories = yaml.load(f, Loader=yaml.FullLoader)

log("Creating directories")
for d in directories.values():
    if not os.path.exists(d):
        os.makedirs(d)

log("Defining folders")
output_folder = directories["plot_output_folder"]
tchain_folder_netcdf = directories["tchain_folder"]
ctd_folder_netcdf = directories["ctd_folder"]
pp_mooring_par_folder_netcdf = directories["pp_mooring_folder_par"]
pp_mooring_do_folder_netcdf = directories["pp_mooring_folder_do"]
thetis_folder_netdf = directories["thetis_folder"]
idronaut_folder_netcdf = directories["idronaut_folder"]
scripts_folder = directories["scripts_folder"]

log("Get faulty dates for idronaut")
f = open(os.path.join(scripts_folder, "idronaut_faulty.json"))
dates2exclude = json.load(f)

log("Read in NetCDF data")
try:
    thetis_all = read_in_multiple_files(startyear=startyear, endyear=endyear, folder=thetis_folder_netdf, pr=False)
    pp_do_all = read_in_multiple_files(startyear=startyear, endyear=endyear, folder=pp_mooring_do_folder_netcdf,
                                       pr=False)
    pp_par_all = read_in_multiple_files(startyear=startyear, endyear=endyear, folder=pp_mooring_par_folder_netcdf,
                                        pr=False)
    tchain_all = read_in_multiple_files(startyear=startyear, endyear=endyear, folder=tchain_folder_netcdf, pr=False)
    tchain_all = tchain_all.temp.where(tchain_all.interp_temp < 1)
    tchain_all.attrs["source"] = "Temperature Chain"
    idronaut_all = read_in_multiple_files(startyear=startyear, endyear=endyear, folder=idronaut_folder_netcdf, pr=False)
    ctd_all = read_in_multiple_files(startyear=startyear, endyear=endyear, folder=ctd_folder_netcdf, pr=False)
except:
    log("Failed to read in netcdf data")

log("Manual deletion of faulty outliers")
try:
    pp_do_all = clean_pp(pp_do_all, var="do")
    pp_par_all = clean_pp(pp_par_all, var="par")
    idronaut_all = clean_idronaut(idronaut_all, dates2exclude=dates2exclude)
except:
    log("Failed manual deletion of faulty outliers")

# define common depth
thetis_depths_limit = tchain_all.depth.values[3:35] * -1

# change depth coordinates for easier plotting
log("change depth coordinates for easier plotting")
thetis_all.coords['depth'] = (thetis_all.coords['depth'] * -1)
idronaut_all.coords['Press'] = (idronaut_all.coords['Press'] * -1)
tchain_all.coords['depth'] = (tchain_all.coords['depth'] * -1)
ctd_all.coords['depth'] = (ctd_all.coords['depth'] * -1)
idronaut_all = idronaut_all.rename({'Press': 'depth'})

# rename variables
log("rename variables")
idronaut_all = idronaut_all.rename({'Chl': 'chla', 'Sal': 'sal', 'Temp': 'temp', 'Cond': 'cond'})
ctd_all = ctd_all.rename({'Chl_A': 'chla', 'SALIN': 'sal', 'Temp': 'temp', 'Cond': 'cond', 'DO_mg': 'do'})

# reducing depth information
# reduce to same depths
log("reducing depth information")
thetis_all_less_depths = thetis_all.sel(depth=thetis_depths_limit, method='nearest')
ctd_all_less_depths = ctd_all.sel(depth=thetis_depths_limit, method='nearest')
tchain_all_less_depths = tchain_all.sel(depth=thetis_depths_limit, method='nearest')
idronaut_all_less_depths = idronaut_all.sel(depth=thetis_depths_limit, method='nearest')

# night only values
log("create night only files")
thetis_all_less_depths_night = get_night(thetis_all_less_depths)
idronaut_all_less_depths_night = get_night(idronaut_all_less_depths)
ctd_all_less_depths_night = get_night(ctd_all_less_depths)

# reduce the temporal high resolution instruments to lower resolution
log("reduce the temporal high resolution instruments to lower resolution")
#try:
pp_par_all_30mins = pp_par_all.resample(time='30min').mean()
tchain_all_30mins = tchain_all_less_depths.resample(time='30min').mean()
pp_do_all_30mins = pp_do_all.resample(time='30min').mean()
pp_do_all_30mins.attrs["source"] = "PP Mooring"
pp_do_all_30mins.attrs["units"] = thetis_all.do.units
pp_par_all_30mins.attrs["source"] = "PP Mooring"
pp_par_all_30mins.attrs["units"] = thetis_all.par.units
tchain_all_30mins.attrs["source"] = "Temperature Chain"
tchain_all_30mins.attrs["units"] = thetis_all.temp.units
#except:
#    log("Failed to reduce the temporal high resolution instruments to lower resolution")
exit(

)
# 12 hour means
log("plot climatology and availability")
try:
    plot_clim(thetis_all, "temp", output_folder=output_folder, cmap="inferno", res="daily")
    plot_clim(thetis_all, "temp", output_folder=output_folder, cmap="inferno", res="monthly")
    plot_samples(thetis_all, "temp", output_folder=output_folder, cmap="viridis", res="monthly")
    plot_samples(idronaut_all, "temp", output_folder=output_folder, cmap="viridis", res="monthly")
    plot_samples(tchain_all, "tchain", output_folder=output_folder, cmap="viridis", res="monthly")
    plot_samples(ctd_all, "temp", output_folder=output_folder, cmap="viridis", res="monthly")
except:
    log("Failed to plot climatology and availability")

# # Selecting matching observations


# 12 hour means
log("Selecting matching observations between instruments")
try:
    thetis_tchain_intersect_nearest, tchain_thetis_intersect_nearest = verification(thetis_all_less_depths,
                                                                                    tchain_all_30mins)
    idronaut_tchain_intersect_nearest, tchain_idronaut_intersect_nearest = verification(idronaut_all_less_depths,
                                                                                        tchain_all_30mins)
    thetis_ctd_intersect_nearest, ctd_thetis_intersect_nearest = verification(thetis_all_less_depths,
                                                                              ctd_all_less_depths)
    thetis_idronaut_intersect_nearest, idronaut_thetis_intersect_nearest = verification(thetis_all_less_depths,
                                                                                        idronaut_all_less_depths)
    ctd_idronaut_intersect_nearest, idronaut_ctd_intersect_nearest = verification(ctd_all_less_depths,
                                                                                  idronaut_all_less_depths)
    idronaut_tchain_intersect_nearest, tchain_idronaut_intersect_nearest = verification(idronaut_all_less_depths,
                                                                                        tchain_all_30mins)
    thetis_idronaut_intersect_nearest_night, idronaut_thetis_intersect_nearest_night = verification(
        thetis_all_less_depths_night, idronaut_all_less_depths_night)
    thetis_pp_par_intersect_nearest, pp_par_thetis_intersect_nearest = verification(thetis_all_less_depths,
                                                                                    pp_par_all_30mins)
    ctd_pp_do_intersect_nearest, pp_do_ctd_intersect_nearest = verification(ctd_all_less_depths, pp_do_all_30mins)
    thetis_idronaut_intersect_nearest_night, idronaut_thetis_intersect_nearest_night = verification(
        thetis_all_less_depths_night, idronaut_all_less_depths_night)
    ctd_idronaut_intersect_nearest_night, idronaut_ctd_intersect_nearest_night = verification(ctd_all_less_depths_night,
                                                                                              idronaut_all_less_depths_night)
    thetis_pp_do_intersect_nearest, pp_do_thetis_intersect_nearest = verification(thetis_all_less_depths,
                                                                                  pp_do_all_30mins)
except:
    log("failed to select matching observations between instruments")

# this vastly increases the plotting speed below
log("load highres data into memory")
pp_do_thetis_intersect_nearest = pp_do_thetis_intersect_nearest.load()
pp_par_thetis_intersect_nearest = pp_par_thetis_intersect_nearest.load()
tchain_thetis_intersect_nearest = tchain_thetis_intersect_nearest.load()
tchain_idronaut_intersect_nearest = tchain_idronaut_intersect_nearest.load()
pp_do_ctd_intersect_nearest = pp_do_ctd_intersect_nearest.load()

# ## Plotting


# create plotting dictionaries
idronaut_thetis_dict = ["chla", "temp", "sal", "cond"]
idronaut_ctd_dict = ["chla", "temp", "pH"]
thetis_ctd_dict = ["chla", "temp", "sal", "cond", "do"]
cc_dict = ["depth", "date"]

# ### Thetis vs Manual CTD


log("plotting verification Thetis vs Manual CTD")
try:
    for i in thetis_ctd_dict:
        for b in cc_dict:
            ver_plotting(thetis_ctd_intersect_nearest, ctd_thetis_intersect_nearest, output_folder=output_folder,
                         var1=i, var2=i, cc=b)
except:
    log("Failed plotting verification Thetis vs Manual CTD")

# ### CTD vs Idronaut


log("plotting verification manual CTD vs Idronaut")
try:
    for i in idronaut_ctd_dict:
        for b in cc_dict:
            ver_plotting(ctd_idronaut_intersect_nearest, idronaut_ctd_intersect_nearest, output_folder=output_folder,
                         var1=i, var2=i, cc=b)
except:
    log("Failed plotting verification manual CTD vs Idronaut")

# ### Idronaut vs Temperature chain


log("plotting verification Idronaut vs Temperature Chain")
try:
    for b in cc_dict:
        ver_plotting_tchain(idronaut_tchain_intersect_nearest, tchain_idronaut_intersect_nearest, "temp", output_folder,
                            cc=b)
except:
    log("Failed plotting verification Idronaut vs Temperature Chain")

ver_plotting_tchain(idronaut_tchain_intersect_nearest, tchain_idronaut_intersect_nearest, "temp", output_folder,
                    cc="date")

# ### Thetis vs Temperature chain


log("plotting verification Thetis vs Temperature Chain")
try:
    for b in cc_dict:
        ver_plotting_tchain(thetis_tchain_intersect_nearest, tchain_thetis_intersect_nearest, "temp", output_folder,
                            cc=b)
except:
    log("Failed plotting verification Thetis vs Temperature Chain")

# ### Thetis vs Idronaut


log("plotting verification Thetis vs Idronaut")
try:
    for i in idronaut_thetis_dict:
        for b in cc_dict:
            ver_plotting(thetis_idronaut_intersect_nearest, idronaut_thetis_intersect_nearest,
                         output_folder=output_folder, var1=i, var2=i, cc=b)
except:
    log("Failed plotting verification Thetis vs Idronaut")

# ### Thetis vs PP Mooring


log("plotting verification Idronaut vs PP Mooring")
try:
    for b in cc_dict:
        ver_plotting_pp(thetis_pp_par_intersect_nearest, pp_par_thetis_intersect_nearest, "par",
                        output_folder=output_folder, cc=b)
        ver_plotting_pp(thetis_pp_do_intersect_nearest, pp_do_thetis_intersect_nearest, "do",
                        output_folder=output_folder, cc=b)
except:
    log("Failed plotting verification Idronaut vs PP Mooring")

# ### Manual CTD vs PP Mooring DO


log("plotting verification Manual CTD vs PP Mooring")
try:
    for b in cc_dict:
        ver_plotting_pp(ctd_pp_do_intersect_nearest, pp_do_ctd_intersect_nearest, "do", output_folder=output_folder,
                        cc=b)
except:
    log("Failed plotting verification Manual CTD vs PP Mooring")

# end of verification
