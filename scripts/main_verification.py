#!/usr/bin/env python
# coding: utf-8

# In[ ]:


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
import git 
import json
import sys
import yaml

from functions_verification import *


# ## Time Range Definition

# In[ ]:


today= datetime.today()


# In[ ]:


today_string=datetime.today().strftime('%Y%m%d')
today_string2=datetime.today().strftime('%Y-%m-%d')


# In[ ]:


startyear=2018
endyear=today.year


# ## Data Read In

# In[ ]:


with open(r"/Volumes/lexplore_hd/scripts/input_python.yaml", "r") as f:
    directories = yaml.load(f, Loader=yaml.FullLoader)


# In[ ]:


log("Creating directories")
for d in directories.values():
    if not os.path.exists(d):
        os.makedirs(d)


# In[ ]:


# defining folders
output_folder=directories["plot_output_folder"]

tchain_folder = directories["tchain_folder"]
tchain_folder_netcdf=tchain_folder+"data/Level2/"

ctd_folder = directories["ctd_folder"]
ctd_folder_netcdf = ctd_folder+"data/Level2B/"

pp_mooring_folder=directories["pp_mooring_folder"]
pp_mooring_par_folder_netcdf=pp_mooring_folder+"data/Level2/LexplorePPMooringPAR/"
pp_mooring_do_folder_netcdf=pp_mooring_folder+"data/Level2/LexplorePPMooringDO/"

thetis_folder = directories["thetis_folder"]
thetis_folder_netdf = thetis_folder+"data/Level2/"

idronaut_folder = directories["idronaut_folder"]
idronaut_folder_netcdf = idronaut_folder+"data/Level2/"

scripts_folder=directories["scripts_folder"]


# In[ ]:


# get faulty dates for idronaut
f = open(scripts_folder+"idronaut_faulty.json")
dates2exclude = json.load(f)


# In[ ]:


log("pull data")
try:
    g = git.cmd.Git(thetis_folder)
    g.pull()
    g = git.cmd.Git(pp_mooring_folder)
    g.pull()
    g = git.cmd.Git(tchain_folder)
    g.pull()
    g = git.cmd.Git(idronaut_folder)
    g.pull()
    g = git.cmd.Git(ctd_folder)
    g.pull()
except:
    log("Failed to pull data")


# In[ ]:


# deletes data on local drive
log("remove corrupt thetis data")
try:
    clean_thetis(thetis_folder_netdf)
except:
    log("Failed to remove corrupt thetis data")


# In[ ]:


log("read in netcdf data")
try:
    thetis_all=read_in_multiple_files(startyear=startyear,endyear=endyear,folder=thetis_folder_netdf,pr=True)
    pp_do_all=read_in_multiple_files(startyear=startyear,endyear=endyear,folder=pp_mooring_do_folder_netcdf,pr=True)
    pp_par_all=read_in_multiple_files(startyear=startyear,endyear=endyear,folder=pp_mooring_par_folder_netcdf,pr=True)
    tchain_all=read_in_multiple_files(startyear=startyear,endyear=endyear,folder=tchain_folder_netcdf,pr=True)
    tchain_all=tchain_all.temp.where(tchain_all.interp_temp<1)
    tchain_all.attrs["source"]="Temperature Chain"
    idronaut_all=read_in_multiple_files(startyear=startyear,endyear=endyear,folder=idronaut_folder_netcdf,pr=True)
    ctd_all=read_in_multiple_files(startyear=startyear,endyear=endyear,folder=ctd_folder_netcdf,pr=True)
except:
    log("Failed to read in netcdf data")


# ## Manual deletion of questionable data

# In[ ]:


log("manual deletion of faulty outliers")
try:
    pp_do_all["5.0m"]=pp_do_all["5.0m"].where(pp_do_all["5.0m"].values<100)
    pp_do_all["10.0m"]=pp_do_all["10.0m"].where(pp_do_all["10.0m"].values<100)
    pp_do_all["30.0m"]=pp_do_all["30.0m"].where(pp_do_all["30.0m"].values<100)
    pp_par_all["5.0m"]=pp_par_all["5.0m"].where(pp_par_all["5.0m"].values<100)
    pp_par_all["10.0m"]=pp_par_all["10.0m"].where(pp_par_all["10.0m"].values<600)
    pp_par_all["30.0m"]=pp_par_all["30.0m"].where(pp_par_all["30.0m"].values<1250)
    idronaut_all=clean_idronaut(idronaut_all,dates2exclude=dates2exclude)
except:
    log("Failed manual deletion of faulty outliers")


# ## PostProcessing

# In[ ]:


# define common depth
thetis_depths_limit=tchain_all.depth.values[3:35]*-1


# In[ ]:


# change depth coordinates for easier plotting
log("change depth coordinates for easier plotting")
thetis_all.coords['depth'] = (thetis_all.coords['depth'] * -1)
idronaut_all.coords['Press'] = (idronaut_all.coords['Press'] * -1)
tchain_all.coords['depth'] = (tchain_all.coords['depth'] * -1)
ctd_all.coords['depth'] = (ctd_all.coords['depth'] * -1)
idronaut_all=idronaut_all.rename({'Press': 'depth'})


# In[ ]:


# reducing depth information
# reduce to same depths
log("reducing depth information")
thetis_all_less_depths=thetis_all.sel(depth=thetis_depths_limit, method='nearest')
ctd_all_less_depths=ctd_all.sel(depth=thetis_depths_limit, method='nearest')
tchain_all_less_depths=tchain_all.sel(depth=thetis_depths_limit, method='nearest')
idronaut_all_less_depths=idronaut_all.sel(depth=thetis_depths_limit, method='nearest')


# In[ ]:


# night only values
log("create night only files")
thetis_all_less_depths_night=get_night(thetis_all_less_depths)
idronaut_all_less_depths_night=get_night(idronaut_all_less_depths)
ctd_all_less_depths_night=get_night(ctd_all_less_depths)


# In[ ]:


# reduce the temporal high resolution instruments to lower resolution
log("reduce the temporal high resolution instruments to lower resolution")
try:
    pp_par_all_30mins=pp_par_all.resample(time='30min').mean()
    tchain_all_30mins=tchain_all_less_depths.resample(time='30min').mean()  
    pp_do_all_30mins=pp_do_all.resample(time='30min').mean()
    pp_do_all_30mins.attrs["source"]="PP Mooring"
    pp_do_all_30mins.attrs["units"]=thetis_all.do.units
    pp_par_all_30mins.attrs["source"]="PP Mooring"
    pp_par_all_30mins.attrs["units"]=thetis_all.par.units
    tchain_all_30mins.attrs["source"]="Temperature Chain"
    tchain_all_30mins.attrs["units"]=thetis_all.temp.units
except:
    log("Failed to reduce the temporal high resolution instruments to lower resolution")


# In[ ]:


# 12 hour means
log("plot 12-hourly time series of thetis")
thetis_all_12hr=thetis_all.resample(time='12h').mean()
fig = plt.figure(figsize=(13, 7))
tplot=thetis_all_12hr.temp.transpose().plot.pcolormesh(levels = 17, cmap=plt.cm.get_cmap('inferno', 21))

label='degree Celsius'
title="Thetis Temperature 12hr resolution"
tplot.colorbar.set_label(label, size=10) 
plt.title(title)


# In[ ]:


plt.show()
fig.savefig(output_folder+title+"_"+label+".pdf")


# In[ ]:


# 12 hour means
log("plot climatology and availability")
try:
    plot_clim(thetis_all,"temp",output_folder=output_folder,cmap="inferno",res="daily")
    plot_clim(thetis_all,"temp",output_folder=output_folder,cmap="inferno",res="monthly")
    plot_samples(thetis_all,"temp",output_folder=output_folder,cmap="viridis",res="monthly")
    plot_samples(idronaut_all,"Temp",output_folder=output_folder,cmap="viridis",res="monthly")
    plot_samples(tchain_all,"tchain",output_folder=output_folder,cmap="viridis",res="monthly")
    plot_samples(ctd_all,"Temp",output_folder=output_folder,cmap="viridis",res="monthly")
except:
    log("Failed to plot climatology and availability")


# # Selecting matching observations

# In[ ]:


# 12 hour means
log("Selecting matching observations between instruments")
try:
    thetis_tchain_intersect_nearest,tchain_thetis_intersect_nearest=verification(thetis_all_less_depths,tchain_all_30mins)
    idronaut_tchain_intersect_nearest,tchain_idronaut_intersect_nearest=verification(idronaut_all_less_depths,tchain_all_30mins)
    thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest=verification(thetis_all_less_depths,ctd_all_less_depths)
    thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest=verification(thetis_all_less_depths,idronaut_all_less_depths)
    ctd_idronaut_intersect_nearest,idronaut_ctd_intersect_nearest=verification(ctd_all_less_depths,idronaut_all_less_depths)
    idronaut_tchain_intersect_nearest,tchain_idronaut_intersect_nearest=verification(idronaut_all_less_depths,tchain_all_30mins)
    thetis_idronaut_intersect_nearest_night,idronaut_thetis_intersect_nearest_night=verification(thetis_all_less_depths_night,idronaut_all_less_depths_night)
    thetis_pp_par_intersect_nearest,pp_par_thetis_intersect_nearest=verification(thetis_all_less_depths,pp_par_all_30mins)
    ctd_pp_do_intersect_nearest,pp_do_ctd_intersect_nearest=verification(ctd_all_less_depths,pp_do_all_30mins) 
    thetis_idronaut_intersect_nearest_night,idronaut_thetis_intersect_nearest_night=verification(thetis_all_less_depths_night,idronaut_all_less_depths_night)
    ctd_idronaut_intersect_nearest_night,idronaut_ctd_intersect_nearest_night=verification(ctd_all_less_depths_night,idronaut_all_less_depths_night)
    thetis_pp_do_intersect_nearest,pp_do_thetis_intersect_nearest=verification(thetis_all_less_depths,pp_do_all_30mins)
except:
    log("failed to select matching observations between instruments")


# In[ ]:


# this vastly increases the plotting speed below
log("load highres data into memory")
pp_do_thetis_intersect_nearest=pp_do_thetis_intersect_nearest.load()
pp_par_thetis_intersect_nearest=pp_par_thetis_intersect_nearest.load()
tchain_thetis_intersect_nearest=tchain_thetis_intersect_nearest.load()
tchain_idronaut_intersect_nearest=tchain_idronaut_intersect_nearest.load()
pp_do_ctd_intersect_nearest=pp_do_ctd_intersect_nearest.load()


# ## Plotting

# ### Thetis vs Manual CTD

# In[ ]:


log("plotting verification Thetis vs Manual CTD")
try:
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"temp","Temp",output_folder,cc="date")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"chla","Chl_A",output_folder,cc="date")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"do","DO_mg",output_folder,cc="date")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"cond","Cond",output_folder,cc="date")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"sal","SALIN",output_folder,cc="date")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"temp","Temp",output_folder,cc="depth")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"chla","Chl_A",output_folder,cc="depth")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"do","DO_mg",output_folder,cc="depth")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"cond","Cond",output_folder,cc="depth")
    ver_plotting(thetis_ctd_intersect_nearest,ctd_thetis_intersect_nearest,"sal","SALIN",output_folder,cc="depth")
except:
    log("Failed plotting verification Thetis vs Manual CTD")


# ### CTD vs Idronaut

# In[ ]:


log("plotting verification manual CTD vs Idronaut")
try:
    ver_plotting(ctd_idronaut_intersect_nearest,idronaut_ctd_intersect_nearest,"Temp","Temp",output_folder,cc="date")
    ver_plotting(ctd_idronaut_intersect_nearest,idronaut_ctd_intersect_nearest,"Temp","Temp",output_folder,cc="depth")
    ver_plotting(ctd_idronaut_intersect_nearest,idronaut_ctd_intersect_nearest,"Chl_A","Chl",output_folder,cc="date")
    ver_plotting(ctd_idronaut_intersect_nearest,idronaut_ctd_intersect_nearest,"Chl_A","Chl",output_folder,cc="depth")
    ver_plotting(ctd_idronaut_intersect_nearest,idronaut_ctd_intersect_nearest,"pH","pH",output_folder,cc="date")
    ver_plotting(ctd_idronaut_intersect_nearest,idronaut_ctd_intersect_nearest,"pH","pH",output_folder,cc="depth")
except:
    log("Failed plotting verification manual CTD vs Idronaut")


# ### Idronaut vs Temperature chain

# In[ ]:


log("plotting verification Idronaut vs Temperature Chain")
try:
    ver_plotting_tchain(idronaut_tchain_intersect_nearest,tchain_idronaut_intersect_nearest,"Temp",output_folder,cc="date")
    ver_plotting_tchain(idronaut_tchain_intersect_nearest,tchain_idronaut_intersect_nearest,"Temp",output_folder,cc="depth")
except:
    log("Failed plotting verification Idronaut vs Temperature Chain")


# ### Thetis vs Temperature chain

# In[ ]:


log("plotting verification Thetis vs Temperature Chain")
try:
    ver_plotting_tchain(thetis_tchain_intersect_nearest,tchain_thetis_intersect_nearest,"temp",output_folder,cc="date")
    ver_plotting_tchain(thetis_tchain_intersect_nearest,tchain_thetis_intersect_nearest,"temp",output_folder,cc="depth")
except:
    log("Failed plotting verification Thetis vs Temperature Chain")


# ### Thetis vs Idronaut

# In[ ]:


log("plotting verification Thetis vs Idronaut")
try:
    ver_plotting(thetis_idronaut_intersect_nearest_night,idronaut_thetis_intersect_nearest_night,"chla","Chl",output_folder,cc="date")
    ver_plotting(thetis_idronaut_intersect_nearest_night,idronaut_thetis_intersect_nearest_night,"chla","Chl",output_folder,cc="depth")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"chla","Chl",output_folder,cc="date")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"chla","Chl",output_folder,cc="depth")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"cond","Cond",output_folder,cc="date")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"cond","Cond",output_folder,cc="depth")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"sal","Sal",output_folder,cc="date")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"sal","Sal",output_folder,cc="depth")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"temp","Temp",output_folder,cc="date")
    ver_plotting(thetis_idronaut_intersect_nearest,idronaut_thetis_intersect_nearest,"temp","Temp",output_folder,cc="depth")
except:
    log("Failed plotting verification Thetis vs Idronaut")


# ### Thetis vs PP Mooring

# In[ ]:


log("plotting verification Idronaut vs PP Mooring")
try:
    ver_plotting_pp(thetis_pp_par_intersect_nearest,pp_par_thetis_intersect_nearest,"par",output_folder=output_folder,cc="depth")
    ver_plotting_pp(thetis_pp_par_intersect_nearest,pp_par_thetis_intersect_nearest,"par",output_folder=output_folder,cc="date")
    ver_plotting_pp(thetis_pp_do_intersect_nearest,pp_do_thetis_intersect_nearest,"do",output_folder=output_folder,cc="depth")
    ver_plotting_pp(thetis_pp_do_intersect_nearest,pp_do_thetis_intersect_nearest,"do",output_folder=output_folder,cc="date")
except:
    log("Failed plotting verification Idronaut vs PP Mooring")


# ### Manual CTD vs PP Mooring DO

# In[ ]:


log("plotting verification Manual CTD vs PP Mooring")
try:
    ver_plotting_pp(ctd_pp_do_intersect_nearest,pp_do_ctd_intersect_nearest,"DO_mg",output_folder=output_folder,cc="depth")    ver_plotting_pp(thetis_pp_par_intersect_nearest,pp_par_thetis_intersect_nearest,"par",output_folder=output_folder,cc="date")
    ver_plotting_pp(ctd_pp_do_intersect_nearest,pp_do_ctd_intersect_nearest,"DO_mg",output_folder=output_folder,cc="date")
except:
    log("Failed plotting verification Manual CTD vs PP Mooring")


# In[ ]:


# end of verification

