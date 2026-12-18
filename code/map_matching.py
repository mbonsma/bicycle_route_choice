# ---
# jupyter:
#   jupytext:
#     formats: ipynb,md,py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # Map matching GPS traces to network
#
# **Background**
#
# Based on the review by Berjisian and Bigazzi, the python-based algorithm pgMapMatch seems like a good fit to do the map matching: it is accurate, uses python, and can be customized to work better for cycling. 
#
# **Initial setup steps:**
#
# 1. Creating new environment: I had problems with higher versions of numpy and scipy. Trying to use the versions posted in the GitHub repo also is causing compatibility issues. Somewhere in the middle is the sweet spot. Since the fix on GitHub `mapmatcher.py` for newer scipy versions, requiring scipy=1.8 may no longer be necessary.
# - `conda create -n pgmapmatch2 -c conda-forge python=3 "scipy=1.8"` # after much digging, this seems to be the last version with `._update`
# - `conda activate pgmapmatch2`
# - `conda install -c conda-forge pandas gpxpy psycopg2 sqlalchemy docopt` # remaining package dependencies
#
# 2. Set up postgres and postgis
# - `sudo apt install postgresql-14-pgrouting` # install pgrouting extension for postgres
# - `sudo -u postgres -i` # change to user 'postgres'
# - `psql` # start postgres, default user is "postgres"
# - `\password postgres` # set the password for user postgres to "postgres"
# - `createdb postgres-local` # create database, run from postgres@madeleine bash, not psql
# - 
# Note: I had to uninstall postgres and reinstall it to allow me to install a compatible version of postgis. If this applies, do this before step 2:
# - `sudo apt-get --purge remove postgresql postgresql-*`
# - `sudo apt update`
# - `sudo apt install postgresql`
# - `sudo apt install postgresql-14-postgis-3`
#
# 3. Connect PostGIS 
# - `psql postgres-local` # connect to db (from bash, not postgres)
#  - `CREATE EXTENSION postgis;` (Fixed wrong folder error by uninstalling and reinstalling newer postgresql and postgis extension)
# - `CREATE EXTENSION pgRouting;`
#
# 4. Save street network to postgis database. Using the [sample data](https://github.com/amillb/pgMapMatch/blob/master/testdata/sf_streets.zip) provided as a shapefile and working in Python:
# ```
# from sqlalchemy import create_engine
# import geopandas as gpd
#
# engine = create_engine("postgresql+psycopg2://postgres:postgres@localhost:5432/database-name")
# sf_streets = gpd.read_file("sf_streets.shp") # sample data
# sf_streets.columns = sf_streets.columns.str.lower() # postgres doesn't like uppercase?
# sf_streets.to_postgis("sf_streets", engine, if_exists = 'replace') # save to postgis database
# ```
# - Streets need id, geometry, start and end nodes, a travel cost in both forward and reverse directions, street length, and speed limit (below)
#
# 5. I was not able to get my trace data to work as a postgis database, so I am running with individual gpx files (see below).
#
# 6. Update database connection info in `config.py`, it will look something like this if using a local database:
# ```
# pgInfo = {'db': 'database-name',
#           'schema': 'public',    # schema with GPS traces and streets table
#           'user': 'postgres',
#           'host': 'localhost',
#           'requirePassword': False  # Prompt for password? Normally, False for localhost
#           }
# ```
#
# Parameters for pgmapmatch:
# - sigma_z for GPS noise: standard deviation in metres for normal distribution between gps points and road network.
#
# **Steps for connecting to database after install is complete:**
# - `conda activate pgmapmatch2` # load environment
# - `sudo -u postgres -i` # change to user 'postgres'
# - `psql postgres-local` # connect to db (from bash, not postgres)

# **Running pgMapMatch:**
#
# - edit config file (config.py)
# - save traces to postgres db (below)
# - `conda activate pgmapmatch2`
# - from GitHub folder: run ipynb notebok `run_pgmapmatch.ipynb`
# - from GitHub folder: `export PYTHONPATH=.`
# - `python pgMapMatch pg sample_postgis_utm 649e18a67da74bac646f8f8b geometry --streets=lts_postgis_utm --write_geom --write_score`

import geopandas as gpd
import pandas as pd
from matplotlib import pyplot as plt
import contextily as cx
import numpy as np
import gpxpy

# output from network_data.py
centreline = gpd.read_file("data/lts_cycling_2023_centreline_bridge_fix.geojson")

# ### Add additional columns

utm_crs = centreline.estimate_utm_crs()

centreline = centreline.to_crs(utm_crs)

centreline['length'] = centreline.length

centreline['km'] = centreline['length']/1000

# The documentation doesn't say this, but the 'cost' column in the sample data is the travel time in hours based on the street speed limit. 
#
# Define the cost based on the length and bike travel speed. Should it be the same as the upper bound in the speed limit column, or a more realistic travel speed? 

bike_speed = 15 # km/h
centreline['cost'] = centreline['km'] / bike_speed

centreline['reverse_cost'] = centreline['cost'] # equal costs, essentially allows bidirectional travel on all edges
# note that if we want to use a different reverse cost, would need to either duplicate all edges to model each direction separately
# or make the reverse cost dependent on the oneway dir code, though this needs careful attention for contraflow bike infrastructure.

centreline['reverse_cost'].median()

# needs a kmh speed column for checking for highways, but I think this is also used to identify "unrealistic" speeds. Try setting this to an upper bound for a reasonable biking avg speed?
centreline['kmh'] = 25

centreline['clazz'] = 31 # if clazz < 15, identifies it as a freeway. This is based on OSM road class and comes from the package `osm2po`.

# ```
# wtr.tag.highway.motorway =       1,  11, 120, car
# wtr.tag.highway.motorway_link =  1,  12, 30,  car
# wtr.tag.highway.trunk =          1,  13, 90,  car
# wtr.tag.highway.trunk_link =     1,  14, 30,  car
# wtr.tag.highway.primary =        1,  15, 70,  car
# wtr.tag.highway.primary_link =   1,  16, 30,  car
# wtr.tag.highway.secondary =      1,  21, 60,  car
# wtr.tag.highway.secondary_link = 1,  22, 30,  car
# wtr.tag.highway.tertiary =       1,  31, 40,  car|bike
# wtr.tag.highway.tertiary_link =  1,  32, 20,  car|bike
# wtr.tag.highway.residential =    1,  41, 40,  car|bike
# wtr.tag.highway.road =           1,  42, 50,  car|bike
# wtr.tag.highway.unclassified =   1,  43, 50,  car|bike
#
# #wtr.tag.highway.service =        1,  51, 5,   car|bike
# #wtr.tag.highway.living_street =  1,  63, 7,   car|bike|foot   
# #wtr.tag.highway.pedestrian =     1,  62, 5,   bike|foot
# #wtr.tag.highway.track =          1,  71, 10,  bike|foot
# #wtr.tag.highway.path =           1,  72, 10,  bike|foot
# #wtr.tag.highway.cycleway =       1,  81, 15,  bike
# #wtr.tag.highway.footway =        2,  91, 5,   foot
# #wtr.tag.highway.steps =          2,  92, 5,   foot
# #wtr.tag.route.ferry =            2,   1, 10,  ferry
# #wtr.tag.railway.rail =           3,   3, 50,  rail
# ```

from sqlalchemy import create_engine

engine = create_engine("postgresql+psycopg2://postgres:postgres@localhost:5432/postgres-local")

# convert all columns to lowercase to not annoy postgres
centreline.columns = centreline.columns.str.lower()

centreline = centreline[['centreline_id', 'linear_name_id', 'linear_name_full',
       'from_intersection_id',
       'to_intersection_id', 'oneway_dir_code',
       'objectid', 'geometry',
       'length', 'km', 'cost', 'reverse_cost', 'kmh', 'clazz']]

centreline['from_intersection_id'] = centreline['from_intersection_id'].astype('int')

centreline['to_intersection_id'] = centreline['to_intersection_id'].astype('int')

centreline = centreline.rename(columns = {'centreline_id':'id', 'from_intersection_id':'source', 'to_intersection_id':'target'})

centreline.to_postgis("centreline_utm", engine, if_exists = 'replace')

# Next, update `config.py` in GitHub/pgMapMatch with database info and column info

# ### Save traces to gpx format

# This includes some data not from Toronto - what will happen in the map matching? They should be discarded probably? 

data1 = pd.read_csv("data/traces_bike_filtered_no_errors.csv") # error-free data
data2 = pd.read_csv("data/traces_bike_filtered_trimmed.csv")

trips_bike_filtered = pd.read_csv("data/trips_bike_filtered.csv")

toronto_sections = trips_bike_filtered[(trips_bike_filtered['start_city'] == 'Toronto') & (trips_bike_filtered['end_city'] == 'Toronto')]['section_id']

# +
data1['section_id2'] = data1['section_id']

data = pd.concat([data1, data2])

data = data[data['section_id'].isin(toronto_sections)]

# +
# make geodataframe with lat-long columns
data_gdf = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data['longitude'], 
                                                                        data['latitude']),
                             crs="EPSG:4326")

data_gdf = data_gdf.to_crs(utm_crs)
# -

data_gdf = data_gdf.sort_values(by = ['trip_id', 'section_id', 'fmt_time'])

import datetime


def save_gpx(gdf, trip_id):
    gpx = gpxpy.gpx.GPX()
    # Create first track in our GPX:
    gpx_track = gpxpy.gpx.GPXTrack()
    gpx.tracks.append(gpx_track)
    
    # Create first segment in our GPX track:
    gpx_segment = gpxpy.gpx.GPXTrackSegment()
    gpx_track.segments.append(gpx_segment)
    
    # Create points:
    for i, row in gdf.iterrows():
        #lat = row['geometry'].y
        lat = row['latitude']
        #lon = row['geometry'].x
        lon = row['longitude']
        ts = row['fmt_time']
        #ts = row['fmt_time'].split('-04')[0] # remove the trailing "-04:00" from string
        ts = datetime.datetime.fromtimestamp(row['ts'])
        gpx_segment.points.append(gpxpy.gpx.GPXTrackPoint(lat, lon, time=ts))
    
    #print('Created GPX:', gpx.to_xml())
    
    # save to file
    with open("data/gpx_traces/{}.gpx".format(trip_id), "w") as f:
        f.write( gpx.to_xml())


# go by sectionid2, which is edited for split trajectories
for i, section_id in enumerate(data_gdf['section_id2'].unique()):
    save_gpx(data_gdf[data_gdf['section_id2'] == section_id], section_id)
    #print(section_id)
