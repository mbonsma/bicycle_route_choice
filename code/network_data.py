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

# # Combine network attributes into a single dataset
#
# Network attributes:
# - [X] LTS (from Bo, fall 2023)
# - [x] Cycling network alone - from Katie, Jan 2025, but can exlude latest infrastructure
# - [x] Traffic signals: City of Toronto open data catalogue https://open.toronto.ca/dataset/traffic-signals-tabular/
# - [x] Stop signs? From OSM
# - [x] Road class - from the centreline network, does not include date info so might want to ask city for particular network?
#     - Local roads, which feature low traffic speeds and under 2500 vehicles of daily traffic volume and are typically found in residential areas.
#     - Collector roads, which feature medium travel speeds and support traffic movement for between 2500 and 8000 vehicles daily between local roads and arterial roads.
#     - Arterial roads, which feature traffic speeds of at least 40 km/h, daily traffic volumes of over 8000 vehicles, and exist primarily to move traffic across longer distances.
# - [x] Speed limits - ontario road network
# - [x] Elevation: https://geohub.lio.gov.on.ca/maps/mnrf::greater-toronto-area-gta-digital-elevation-model-2002/about
#      - note that osmnx can do elevation and grade calculations from a raster file
# - [x] Land use: University of Toronto digitized from official plan maps (checking with Daniel)
# - [x] Forest and land cover? https://open.toronto.ca/dataset/forest-and-land-cover/ (from 2018)
# - [x] Lighting? see open data catalogue
# - [ ] Noise? e.g. No More Noise Toronto https://storymaps.arcgis.com/stories/0cbf700b7e7b4c01a5f12f27c3152c12
#
# In City of Toronto open data catalogue, datasets generally have date info for individual items. 
#
# Land use: to simplify the categorization for use
# in the route choice model, categories are grouped as shown below.
# - Natural: parks and natural areas
# - Neighborhood: apartment neighborhoods and standard neighborhoods
# - Mixed-use: mixed-use areas
# - Employment: general and core employment areas
#

import numpy as np
import pandas as pd
import geopandas as gpd
import contextily as cx
import osmnx as ox
from matplotlib import pyplot as plt
import shapely
from tqdm import tqdm
import os, pickle
from glob import glob
from pyogrio import read_dataframe # faster than geopandas
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.colors
import rasterio # for working with raster data
from pyogrio import read_dataframe
from shapely.geometry import LineString, MultiLineString
# for line border, https://stackoverflow.com/questions/12729529/can-i-give-a-border-outline-to-a-line-in-matplotlib-plot-function
import matplotlib.patheffects as pe

from functions import lts_colour

# ## Load data

# downloaded 2025-09-18 from https://open.toronto.ca/dataset/toronto-centreline-tcl/
centreline_2025 = read_dataframe("../Cycling_data/route_choice/centreline/Centreline - Version 2 - 4326.geojson")

# file dated Nov 2023 provided by City of Toronto
centreline = read_dataframe("../Cycling_data/route_choice/centreline/Centreline_2023-11-29/CENTRELINE_WGS84.shp")

# edit column names to be a bit more explanatory, by comparison with geojson column names in latest file
c_cols = ['centreline_id', 'linear_name_id', 'linear_name_full', 'linear_name_full_legal', 'address_l',
       'address_r', 'parity_l', 'parity_r', 'lo_num_l', 'hi_num_l', 'lo_num_r',
       'hi_num_r', 'begin_addr_point_id_l', 'end_addr_point_id_l', 'begin_addr_point_id_r', 'end_addr_point_id_r',
       'begin_addr_l', 'end_addr_l', 'begin_addr_r', 'end_addr_r', 'low_num_odd',
       'high_num_odd', 'low_num_even', 'high_num_even', 'linear_name', 'linear_name_type',
       'linear_name_dir', 'linear_name_desc', 'linear_name_label', 'from_intersection_id', 'to_intersection_id',
       'oneway_dir_code', 'oneway_dir_code_desc', 'feature_code', 'feature_code_desc', 'jurisdiction',
       'centreline_status', 'objectid', 'mi_prinx', 'shape__len', 'geometry']

centreline.columns = c_cols

# Centreline 2025 network geometry are "MULTILINESTRING" each with one line.

# +
centreline_2025.columns = centreline_2025.columns.str.lower()

# centreline 2025 network geometry is "multilinestring", so extract single linestring inside
centreline_2025['geometry'] = centreline_2025['geometry'].apply(lambda x: x.geoms[0])

# -

# https://open.toronto.ca/dataset/cycling-network/, received from city in Feb 2025
cycling_network = read_dataframe("../Cycling_data/route_choice/cycling_network/Existing_Cycling_Network_2025_OpenData/Existing_Cycling_Network_2025_OpenData.shp")

# version aligned with centreline network, received from city in August 2025
cycling_network_centreline = read_dataframe("../Cycling_data/route_choice/cycling_network/Existing_Cycling_Network_20250805/Existing_Cycling_Network_20250805.shp")

utm_crs = centreline.estimate_utm_crs()

# Bo's LTS file for November 2023
lts = read_dataframe("../Cycling_data/LTS/LTS_map_files/2023-11/LTS_network_Nov2023/Nov2023_lts_network.shp")
lts = lts.to_crs(utm_crs)

lts = lts_colour(lts)

centreline = centreline.to_crs(utm_crs)
centreline_2025 = centreline_2025.to_crs(utm_crs)

# ## Process centreline file
#
# 1. Diagnose mismatch between LTS file and centreline file - labels have changed, how to match? Which to use as the base network?
# 2. Remove non-cycling roads: highways, railways, ramps, shoreline

# Bo's LTS file was based on the 2021 centreline network file, so there are some elements (7%) that are missing from the 2025 centreline network. 

# remove things that can't be biked on
centreline = centreline[~centreline['feature_code_desc'].isin(['Expressway', 'Expressway Ramp', 'River', 'Hydro Line', 'Major Railway',
                                  'Major Shoreline', 'Creek/Tributary', 'Minor Railway',  'Geostatistical line', 
                                                'Busway', 'Collector Ramp',  'Ferry Route', 'Minor Shoreline (Land locked)'])]

# Example mismatch between LTS and centreline network:

# +
fig, ax = plt.subplots()

lts.cx[614240:614393, 4.8357e6:4.8358e6].plot(ax = ax)
#lts[~(lts['lfn_id'].isin(centreline['LINEAR_NAME_ID']))].head(5).tail(3).plot(ax = ax)
#centreline[centreline['LINEAR_NAME_FULL'].str.lower().str.contains('briarcrest')].plot(ax = ax, color = 'orange', alpha = 0.5)
centreline.cx[614240:614393,4.8357e6:4.8358e6].plot(ax = ax, color = 'orange', alpha = 0.5)
# -

lts_missing = lts[~lts['geo_id'].isin(centreline['centreline_id'])]

print(lts_missing.shape)

print(lts_missing.shape[0] / lts.shape[0])

# November 2023 centreline is only 2% different from LTS network.

# +
fig, ax = plt.subplots()

ax.hist(lts_missing.length, bins = 30)

ax.set_xlabel("Segment length (m)")
ax.set_ylabel("LTS 2023 segments not in Nov 2023 centreline network")
# -

# ## Cycling network
#
# Do this section first because it involves adding a couple of new segments to match the cycling network file.
#
# - [x] Remove sections added after 2023
# - [x] Downgrade sections upgraded after 2023
#
# The cycling_network file has install and upgrade dates but is not aligned to the centreline file; the centreline file does not have dates but is aligned to the centreline file for easy merging. 
#
# Steps:
# - [x] Identify cycling network segments installed in 2023 or earlier
# - [x] Calculate intersection with centreline network

cycling_network = cycling_network.to_crs(utm_crs)

# rename to fix "Lane / Ln" mixup
cycling_network_centreline.loc[cycling_network_centreline['LINEAR_NAM'].str.contains('Deauville'), 'LINEAR_NAM'] = 'Deauville Lane'

# The centreline-aligned file is not very useful to us since the centreline network version is different. There are too many gaps if we just match centreline ids. Solution: calculate direct intersection between cycling network and centreline file.

# keep only things installed 2023 or earlier
cycling_network_match = cycling_network[(cycling_network['INSTALLED'] < 2024)]

cycling_network_match['id'] = cycling_network_match.index

# Add a few missing edges from 2025 centreline file.
# After doing this there will be some edges that are essentially duplicated, but I wanted to keep the whole street to preserve the node connections further up for routing purposes.

# +
# morningside trail ids missing from 2023 file
morningside_trl = [30144463, 30146305, 30144486, 30146431, 30146432, 30144469,
       30144473, 30146304, 30145897, 30145898, 30146302, 30144479,
       60006154]

# add cherry street - missing from 2023 file
centreline = pd.concat([centreline, 
                        centreline_2025[centreline_2025['linear_name_full'].str.contains('Cherry St')].drop(columns = '_id')])


centreline = pd.concat([centreline,
        centreline_2025.cx[6.438e5: 6.46e5, 4.848e6:4.8495e6][centreline_2025['linear_name_full'] == 'Gatineau Hydro Corridor Trl'],
                       centreline_2025[centreline_2025['centreline_id'].isin(morningside_trl)]])
# -

# Check that added edges retain network connections. Duplicated edges should have the same from and to nodes in order to connect to network.

cherry_ids = centreline_2025[centreline_2025['linear_name_full'].str.contains('Cherry St')].drop(columns = '_id')['centreline_id']

centreline = centreline.drop_duplicates(subset = 'centreline_id', keep = 'last')

# first count centreline id, fnode, and tnode, then count just centreline ids. If shapes match, then we're good.
assert (centreline[['centreline_id', 'from_intersection_id', 'to_intersection_id']].value_counts().shape[0]
              == centreline[['centreline_id']].value_counts().shape[0])

centreline = centreline.reset_index()

buffer = 15
buffered = centreline.buffer(buffer)

# +
inds = []
merge_ids = []

for i, row in tqdm(centreline.iterrows()):
    geom = buffered.loc[i]
    segment_length = row['geometry'].length
    # if the segment is too short to effectively match, set it aside and use connecting streets if possible. 
    #if segment_length < 2*buffer:
    #    continue
        
    intersect = cycling_network_match[cycling_network_match.intersects(geom, align = False)]
    if len(intersect) == 0:
        #print("no intersection")
        continue
    
    intersect_lengths = intersect.intersection(geom).length

    if np.max(intersect_lengths) < 0.8*segment_length: # length of overlap is less than 80%
        continue
    
    if np.all(intersect_lengths <= 2*buffer): # length of overlap is less than buffer
        #print("no long intersection", np.max(intersect_lengths), segment_length)
        continue

    inds.append(row['centreline_id'])
    # take the longest intersecting segment and assign
    max_intersection = intersect_lengths.index[intersect_lengths.argmax()]
    merge_ids.append(intersect.loc[max_intersection, 'id'])
    
# -

print(cycling_network_match.shape)

# the cycling network file is less granular than the centreline file, so this larger number is expected.
print(len(merge_ids))

merge_id_dict = dict(zip(inds, merge_ids))

centreline['id'] = centreline['centreline_id'].map(merge_id_dict)

centreline_keep_cols = ['centreline_id', 'id', 'linear_name_id', 'linear_name_full','linear_name', 'linear_name_type', 'linear_name_dir',
        'from_intersection_id',
       'to_intersection_id', 'oneway_dir_code', 'oneway_dir_code_desc',
       'feature_code', 'feature_code_desc', 'geometry']

# save join info for road class, drop from saved file
centreline[['feature_code', 'feature_code_desc']].drop_duplicates().to_csv("data/network_components/feature_code_desc.csv", index = None)

# merge lts
lts_cycling = centreline[centreline_keep_cols].merge(lts.drop(columns = ['shape_leng', 'colour', 'lts_string', 'geometry']), left_on = 'centreline_id', right_on = 'geo_id', how = 'left')

# merge cycling info
lts_cycling = lts_cycling.merge(cycling_network_match.drop(columns = 'geometry'), on = 'id', how = 'left')

print(lts_cycling.shape)

# +
fig, ax = plt.subplots(figsize = (12,12))

# plot full cycling network without sharrows
cycling_network[(cycling_network['INSTALLED'] < 2024)
            & ~(cycling_network['INFRA_HIGH'].isin(['Signed Route (No Pavement Markings)',
                                                   'Sharrows', 'Sharrows - Wayfinding',
                                                  'Sharrows - Arterial - Connector',
                                                   'Sharrows - Arterial']))].plot(ax = ax, linewidth = 3)

lts_cycling[lts_cycling['INFRA_HIGH'].isin(['Multi-Use Trail', 'Multi-Use Trail - Entrance',
       'Multi-Use Trail - Existing Connector', 'Cycle Track',
       'Bike Lane',
       'Cycle Track - Contraflow',
       'Bike Lane - Contraflow', 'Park Road',
       'Multi-Use Trail - Boulevard', 
       'Multi-Use Trail - Connector', 'Bike Lane - Buffered',
       'Bi-Directional Cycle Track'])].plot(ax = ax, color = 'orange', linewidth = 2)

plt.tight_layout()

plt.savefig("cycling_network_matched_to_centreline.pdf")

# +
fig, ax = plt.subplots(figsize = (12,12))

# plot full cycling network without sharrows
cycling_network[(cycling_network['INSTALLED'] < 2024)
            & ~(cycling_network['INFRA_HIGH'].isin(['Signed Route (No Pavement Markings)',
                                                   'Sharrows', 'Sharrows - Wayfinding',
                                                  'Sharrows - Arterial - Connector',
                                                   'Sharrows - Arterial']))].plot(ax = ax, linewidth = 3)

#buffered.plot(ax = ax, color = 'k', linewidth = 1)

lts_cycling[lts_cycling['INFRA_HIGH'].isin(['Multi-Use Trail', 'Multi-Use Trail - Entrance',
       'Multi-Use Trail - Existing Connector', 'Cycle Track',
       'Bike Lane',
       'Cycle Track - Contraflow',
       'Bike Lane - Contraflow', 'Park Road',
       'Multi-Use Trail - Boulevard', 
       'Multi-Use Trail - Connector', 'Bike Lane - Buffered',
       'Bi-Directional Cycle Track'])].plot(ax = ax, color = 'orange', linewidth = 2)

ax.set_xlim(6.32e5, 6.38e5)
ax.set_ylim(4.832e6, 4.838e6)

# -

# #### Check upgraded sections 
#
# Compare 2023 LTS and cycling network, infer result of upgrade?

# Check each upgraded section. If the original LTS matches the new facility label, assume the new facility label is unchanged in the upgrade. 
# - check on streetview that the facility label in the "upgraded" dataframe matches
# - check on map that LTS label matches
# - add flag to reject or keep infrastructure label
#
# E.g. Bloor street W underpass at the train tracks by Dundas West: says upgraded 2024, but streetview in 2023 shows cycle track, so label is good.
#
# Bloor st. w. outside UofT was under major construction at the time, building the new cycle track. Should this change the label? We can't really do this for everywhere, not feasible. 
#
# Notes:
# - leaside bridge needs to go back to "bike lane", same with Millwood Road (bike lane ends at overlea blvd)
# - Palmerston-Tecumseh: the road markings and general architecture were done in 2022-2023, upgraded to permanent materials in 2024. So these can stay as they were. 
# - some sections of Palmerston were done in July 2022:
#     - London to Bloor
#     - College to Robinson
# - I think Palmerston can keep the new infra classification.
# - Pape should go back to nothing
# - tecumseth between Richmond and adelaide: contraflow bike lane + bike lane in July 2022
# - St. George St.: should become painted "bike lane"
# - University stays the same, upgraded to permanent
# - Wellesley stays the same, upgraded with more kerbs and paint
# - Woodbine stays the same
#
# So just Leaside, Millwood, Pape, and St. George need to be reverted from the upgrades.

# if installed after December 2023, don't use
# if upgraded after December 2023, use previous infrastructure type
upgraded = cycling_network[(cycling_network['UPGRADED'] > 2023)]

lts_upgrades = []
# created by hand after inspection
latest_is_correct = [1,1,1,1,1,0,0,1,1,1,1,1,1,1,0,0,1,1,1,1,1,1,1,1]

upgraded = upgraded.sort_values(by = 'STREET_NAM')

for street, group in upgraded.groupby('STREET_NAM'):
    print(street)
    lts_subset = lts.cx[group.bounds['minx'].min():group.bounds['maxx'].max(), 
        group.bounds['miny'].min():group.bounds['maxy'].max()]
    lts_upgrades.append(lts_subset)
    
    if os.path.exists("{}_upgrade.png".format(street)):
        continue
    fig, ax = plt.subplots()
    group.plot(ax = ax, linewidth = 3, color = 'k', alpha = 0.5)
    cx.add_basemap(ax = ax, crs = group.crs, source=cx.providers.CartoDB.Positron)
    ax.set_title(street)

    lts_subset.plot(ax = ax, color = lts_subset['colour'])
    plt.tight_layout()
    plt.savefig("{}_upgrade.png".format(street), dpi = 300)
    plt.close()

# Next, find corresponding section in centreline file

upgraded['update'] = latest_is_correct

# +
# now get specific overlaps
upgraded_segments_centreline = []
buffer = 5 # metres

for i, row in upgraded[upgraded['update'] == 0].iterrows():
    # with a small buffer, this now works.
    intersect = lts_cycling[(lts_cycling['geometry'].intersects(row['geometry'].buffer(buffer)))]

    name_start = row['STREET_NAM'].lower().split(' ')[0]
                            

    # filter side streets
    intersect2 =  intersect[~(((intersect['FROM_STREE'].str.lower().str.contains(row['STREET_NAM'].lower()))
                        | (intersect['TO_STREET'].str.lower().str.contains(row['STREET_NAM'].lower())))
                        & ~(intersect['linear_name_full'].str.lower().str.contains(row['STREET_NAM'].lower())))]

    # if they only overlap at the corners
    intersect3 = intersect2[~(intersect2.intersection(row['geometry'].buffer(buffer)).length <= buffer)]
    
    
    if len(intersect) == 0:
        print("No overlapping centreline segments")
        continue
    upgraded_segments_centreline.append(intersect3)
# -

if not os.path.exists("upgraded_post_2023_comparison.pdf"):

    fig, ax = plt.subplots(figsize = (10,10))
    
    #cycling_network_centreline.plot(ax = ax, color = 'k', alpha = 0.3, linewidth = 3)
    pd.concat(upgraded_segments_centreline).plot(ax = ax, linewidth = 2, alpha = 0.5, label = 'centreline-aligned network')
    upgraded[upgraded['update'] == 0].plot(ax = ax, color = 'orange', alpha = 0.7, label = 'cycling network', linewidth = 1)
    cx.add_basemap(ax = ax, crs = utm_crs, zoom = 14, source=cx.providers.CartoDB.Positron)
    
    
    ax.set_xticks([])
    ax.set_yticks([])
    
    ax.legend(loc = 'upper left')
    
    plt.tight_layout()
    
    plt.savefig("upgraded_post_2023_comparison.pdf")
    plt.savefig("upgraded_post_2023_comparison.png", dpi  = 300)

# Now assign correct infrastructure type

# +
# leaside bridge & millwood, St. George
lts_cycling.loc[(lts_cycling.index.isin(pd.concat(upgraded_segments_centreline).index))
                                & ((lts_cycling['linear_name_full'] == 'Leaside Bdge')
                                   | (lts_cycling['linear_name_full'] == 'Millwood Rd')
                                   | (lts_cycling['linear_name_full'] == 'St George St')),
                                'INFRA_HIGH'] = 'Bike Lane'

lts_cycling.loc[(lts_cycling.index.isin(pd.concat(upgraded_segments_centreline).index))
                                & ((lts_cycling['linear_name_full'] == 'Leaside Bdge')
                                   | (lts_cycling['linear_name_full'] == 'Millwood Rd')
                                   | (lts_cycling['linear_name_full'] == 'St George St')),
                                'INFRA_LOWO'] = 'Bike Lane'

# +
# pape
lts_cycling.loc[(lts_cycling.index.isin(pd.concat(upgraded_segments_centreline).index))
                                & (lts_cycling['linear_name_full'] == 'Pape Ave'),
                                'INFRA_HIGH'] = None

lts_cycling.loc[(lts_cycling.index.isin(pd.concat(upgraded_segments_centreline).index))
                                & (lts_cycling['linear_name_full'] == 'Pape Ave'),
                                'INFRA_LOWO'] = None
# -

# ### Street parking
#
# In July 2021 file from Bo
#
# - Final speed: Average motor traffic speed during morning rush hour. The GTA model provides estimates only for major arterials; missing values are filled with the posted speed limit at the time. Some entries remain missing, mostly for walkways or multi-use pathways where LTS can be determined without vehicle speed. 
# - With_parking: Equals 1 if on-street parking exists on either side of the road segment, and 0 otherwise.
# - From Bo: GTASpeed_1–3 should be the speeds in morning peak hours, midday, and evening peak hours, respectively.

lts_2021_base = read_dataframe("../Cycling_data/LTS/LTS_map_files/2021/july2021/LTS_July2021.shp")

# This file has duplicate centreline IDs with different speeds, I assume because GTAModel speeds were defined on a finer scale than the centreline geometry.
#
# The geometry itself is not split, so I think the best we can do is average for the segments that are multiply-defined.

lts_cycling = lts_cycling.drop(columns = 'geo_id')

# parking has all the same values
assert np.all(lts_2021_base.groupby('GEO_ID')['with_parki'].nunique().reset_index()['with_parki'] == 1)

# average speeds for shared segments
lts_2021_base = lts_2021_base.groupby('GEO_ID')[['Final_Spee', 'with_parki']].mean().reset_index()

assert len(lts_2021_base['GEO_ID'].unique()) == lts_2021_base.shape[0]

lts_cycling = lts_cycling.merge(lts_2021_base[['GEO_ID', 'with_parki', 'Final_Spee']], 
                                left_on = 'centreline_id', right_on = 'GEO_ID', how = 'left')

lts_cycling = lts_cycling.drop(columns = 'GEO_ID')

# centreline id has to be unique for pgMapMatch
assert len(lts_cycling) == len(lts_cycling['centreline_id'].unique())
lts_cycling.drop(columns = 'feature_code_desc').to_file("data/lts_cycling_2023_centreline.geojson")

print(lts_cycling.shape)

# ## Traffic signals
#
# - These aren't aligned to the centreline network, so just do spatial matching to node
# - Remove any installed 2024 or later
# - Check if any are upgraded / changed
# - Dataset includes LPI activation date separate from activation date. Could also include this in network?
#
# Steps:
# - get nodes from centreline network
# - spatially match signals to nodes

# Mode of control: from glossary of https://www.toronto.ca/wp-content/uploads/2021/01/964c-TSSignal-OptimizationSynchro-11-Guidelines.pdf
#
# - SA1: Semi-actuated 1. A signal operation in which one or more phases are actuated, however
# the main street, side street and associated pedestrian phases are on
# recall. Vehicle detection is provided for actuated phases (typically a
# turning movement).
# - SA2: Semi-actuated 2. A signal operation in which the signal display will not change to the side street unless a vehicle or pedestrian has been detected. [In these cases no walk sign is given unless the pedestrian button is pushed.](https://www.toronto.ca/home/311-toronto-at-your-service/find-service-information/article/?kb=kA06g000001cwPTCAY)
# - SAP: Semi-actuated Pedestrian. A signal operation in which signals will not change to the side street unless a vehicle or pedestrian has been detected, and in which the side street will serve the pedestrian "walk" phase regardless of whether or
# not a pedestrian call has been received.
# - FT: Fixed Time. A signal operation in which the vehicle signal indication changes
#  automatically from the main street to the side street, and back, even if
# there are no vehicles/pedestrians wishing to cross the main street.
# - PA: Pedestrian Actuated. A signal operation at a mid-block pedestrian crossing that is actuated by
#   a pedestrian pushbutton. It provides pedestrians with a protected
#  crossing opportunity by requiring motorists to stop at the signal.
# - MPS: Midblock Pedestrian Signal. A control device dedicated primarily to providing pedestrian right-of-way
#   at midblock locations. Main road traffic is fully signalised. The pedestrian
# phase is called by pedestrian pushbuttons.
# - SAV: Semi-actuated vehicle. A signal operation in which there is no pedestrian crossing across the
# of main street and side street phase is actuated and extendible by vehicle
# call only.
# - IPS: Intersection pedestrian signal. A control device dedicated primarily to providing pedestrian right-of-way
#  at an intersection. Main road traffic is fully signalized while the side
#  road(s) are controlled with stop signs. They are also known as "Half
# Signals".

# load intermediate save file
lts_cycling = read_dataframe("data/lts_cycling_2023_centreline.geojson")

print(lts_cycling.shape)

utm_crs = lts_cycling.crs

# downloaded 2025-09-17 from https://open.toronto.ca/dataset/traffic-signals-tabular/
signals = read_dataframe("../Cycling_data/route_choice/traffic_signals/Traffic Signal - 4326.geojson")

signals_2023 = signals[signals['ACTIVATIONDATE'].dt.year < 2023]
signals_2023 = signals_2023.to_crs(utm_crs)

# round points to 10 cm to not get precision error duplicates of nodes
# node1 is at the start of segment, node 2 is at the end of segment
lts_cycling["node1"] = shapely.wkt.loads(shapely.wkt.dumps(shapely.get_point(lts_cycling['geometry'], 0), rounding_precision = 1))
lts_cycling["node2"] = shapely.wkt.loads(shapely.wkt.dumps(shapely.get_point(lts_cycling['geometry'], -1), rounding_precision = 1))

# all overlaps should be the same if digitization direction is respected
fnodes = lts_cycling[['from_intersection_id', 'node1']].drop_duplicates()
tnodes = lts_cycling[['to_intersection_id', 'node2']].drop_duplicates()

fnodes.columns = ['node_id', 'geometry']
tnodes.columns = ['node_id', 'geometry']

# Nodes appear multiple times in the network as "from" and "to" nodes of various segments. We want to construct a dataframe of unique nodes. After dropping duplicates on ID and geometry., we still have some duplicated nodes by node ID.

print((fnodes['node_id'].value_counts() == 2).sum())
print((tnodes['node_id'].value_counts() == 2).sum())

nodes_df = pd.concat([fnodes,tnodes]).drop_duplicates()

nodes_df.shape

# 20 cm precision
nodes_df['geometry'] = shapely.set_precision(nodes_df['geometry'],0.2)

nodes_df = nodes_df.drop_duplicates()

node_count = nodes_df['node_id'].value_counts().reset_index()

print(node_count.head(10))

# By inspecting these cases, they are all clearly the same node, just with slight differences in coordinate precision. 
# - Drop duplicates on node ID above and keep first. 

# +
#nodes_df[nodes_df['node_id'].isin(node_count[node_count['count'] > 1]['node_id'])].sort_values(by = 'node_id')
# -

nodes_df = pd.concat([fnodes,tnodes])
nodes_df = nodes_df.drop_duplicates(subset = 'node_id', keep = 'first')

# #### Join signals to nodes

# Want to strike a balance between merging signal info wherever possible (i.e. only midblock crossings left out) and not merging the wrong intersections together.
#
# Better to err on the side of a larger buffer: in practice, I could detour to a pedestrian crossover when crossing the street, if these are available.

nodes_df = gpd.GeoDataFrame(nodes_df, geometry = nodes_df['geometry'])

nodes_df = nodes_df.set_crs(utm_crs)

# Remove 93 midblock crossings - not going to be part of network

print((signals_2023['CONTROL_MODE'] == 'PA - MPS').sum())

signals_2023 = signals_2023[~(signals_2023['CONTROL_MODE'] == 'PA - MPS')]


# Need to also check for things like street names matching, where possible

def match_signals(nodes_df, network, signals, buffer = 30):
    """
    Match signals to centreline network nodes.

    Parameters:
    nodes_df (gdf): GeoDataFrame of node IDs and point geometry
    network (gdf): corresponding centreline network with the same named nodes and corresponding edges
    signals (gdf): GeoDataFrame of signal type and point geometry
    buffer (float): buffer in metres to search around centreline nodes. Typical 4-lane road is 15 metres wide or so.

    Returns:
    nodes_df (gdf): GeoDataFrame of node IDs with matched signals
    
    """
    node_ids = []
    no_node = []
    no_name_node = []
    multiples = []
    distance = []

    for i, row in tqdm(nodes_df.iterrows()):
        # switch the order to potentially assign multiple nodes to a signal
        intersect = signals[signals['geometry'].intersects(row['geometry'].buffer(buffer))]
    
        # this may break if the buffer size changes
        # but for now, there is only one signal in the buffer for each node
        assert len(intersect) <= 1
        
        if len(intersect) == 0:
            no_node.append(row.name)
            node_ids.append(np.nan)
            distance.append(np.nan)
            continue
        
        # check street names for matches
        centreline_select = network[(network['from_intersection_id'] == row['node_id']) 
                | (network['to_intersection_id'] == row['node_id'])]
    
        # check that at least one street name matches between centreline and signal street names
        try:
            assert np.any(centreline_select['linear_name'].str.lower().str.split(' ', expand = True)[0].isin(
                                                                    [intersect.iloc[0]['MAIN_STREET'].lower().split(' ')[0],
                                                                    intersect.iloc[0]['SIDE1_STREET'].lower().split(' ')[0],
                                                                    intersect.iloc[0]['SIDE2_STREET'].lower().split(' ')[0]]))
        except AssertionError: # don't include that match
            no_name_node.append(row.name)
            node_ids.append(np.nan)
            distance.append(np.nan)
            continue
    
        node_ids.append(intersect['PX'].values[0])
        distance.append(intersect.distance(row['geometry']).values[0])

    nodes_df['signal_PX'] = node_ids
    nodes_df['signal_distance'] = distance
    
    return nodes_df


nodes_df = match_signals(nodes_df, lts_cycling, signals_2023, buffer = 30)

print("{}% of signals were not assigned to a centreline network node (no node within {} metres).".format(round((signals_2023[~signals_2023['PX'].isin(nodes_df['signal_PX'])].shape[0])
                                                                                                    / len(signals_2023),3)*100,
                                                                                                        buffer))

# 91% of these are midblock signals for private access.

missing = signals_2023[~signals_2023['PX'].isin(nodes_df['signal_PX'])]

print(missing[(missing['PRIVATE_ACCESS'] != "None")
    | (missing['SIDE2_STREET'] == "PRIVATE ACCESS")].shape[0] / len(missing))

# Plot to convince myself of digitization direction

# Looks good, the coordinates are going down and to the left along direction of digitization, matching the start and end nodes

# +
fig, ax = plt.subplots()

lts_cycling[lts_cycling['centreline_id'] == 914785].buffer(100).plot(ax= ax, alpha = 0)
lts_cycling[lts_cycling['centreline_id'] == 914785].plot(ax= ax)

nodes_df[nodes_df['node_id'] == lts_cycling[lts_cycling['centreline_id'] == 914785]['from_intersection_id'].values[0]].plot(ax = ax, 
                                                                                                             color = 'green')
nodes_df[nodes_df['node_id'] == lts_cycling[lts_cycling['centreline_id'] == 914785]['to_intersection_id'].values[0]].plot(ax = ax, 
                                                                                                             color = 'red')

cx.add_basemap(ax = ax, crs = lts_cycling.crs, source = cx.providers.CartoDB.Positron)
# -

# ### Debug signal matching

signal_px = 963

node_subset = nodes_df[nodes_df['signal_PX'].astype('float') == signal_px]

centreline_select = lts_cycling[(lts_cycling['from_intersection_id'].isin(node_subset['node_id'])) 
            | (lts_cycling['to_intersection_id'].isin(node_subset['node_id']))]


# +
fig, ax = plt.subplots()

# dummy to plot better basemap
signals_2023.loc[signals_2023['PX'].astype('int') == signal_px].buffer(50).plot(ax = ax, alpha = 0)

node_subset.plot(ax = ax, markersize= 60, color = 'orange', label = "Centreline network nodes")
signals_2023.loc[signals_2023['PX'].astype('int') == signal_px].buffer(buffer).plot(ax = ax, alpha = 0.3)
signals_2023.loc[signals_2023['PX'].astype('int') == signal_px].plot(ax = ax,
                                                                     color = 'blue', markersize= 40, alpha = 0.5, label = "Traffic signal")

centreline_select['colour'] = np.arange(len(centreline_select)) # plot each segment a different colour
centreline_select.plot(ax = ax, column = 'colour')

ax.legend()

ax.set_xticks([])
ax.set_yticks([])
cx.add_basemap(ax = ax, crs = utm_crs)

plt.tight_layout()

plt.savefig("signal_match_example_signal_px_{}.png".format(signal_px), dpi = 250)
# -

# ## Stop signs
#
# - Get from OSM
# - Using osmnx, download specific time period of data (check code used for Tessa's paper)
# - Can we tell which direction the stop signs apply to?

# output of osm_stop_signs.py
stop_signs = read_dataframe("data/osm_stop_signs_and_signals.geojson")

stop_signs = stop_signs.to_crs(utm_crs)

# Use the same matching code as for traffic signals

# create a column combining highway and stop columns
stop_signs['stop'] = stop_signs['stop'].fillna("")
stop_signs['control'] = stop_signs['highway'] + stop_signs['stop']


# In every case I have inspected (the first 10 or so), using the closest intersecting point works. 
# With a 30 m buffer, we were catching some that don't actually apply, so changed the buffer to 20 m. The overlap seems quite close in most cases, and we are planning to use just all-way stops. 

def match_stop_signs(nodes_df, network, stop_signs, buffer = 20):
    """
    Match signals to centreline network nodes.

    Parameters:
    nodes_df (gdf): GeoDataFrame of node IDs and point geometry
    network (gdf): corresponding centreline network with the same named nodes and corresponding edges
    stop_signs (gdf): GeoDataFrame of stop sign type and point geometry (from OSM)
    buffer (float): buffer in metres to search around centreline nodes. Typical 4-lane road is 15 metres wide or so.

    Returns:
    nodes_df (gdf): GeoDataFrame of node IDs with matched stop signs and signals
    """

    controls = []
    street_counts = []
    no_node = []
    no_name_node = []
    multiples = []
    distance = []
    
    for i, row in tqdm(nodes_df.iterrows()):
        # switch the order to potentially assign multiple nodes to a signal
        intersect = stop_signs[stop_signs['geometry'].intersects(row['geometry'].buffer(buffer))]
    
        if len(intersect) == 0:
            no_node.append(row.name)
            controls.append(np.nan)
            street_counts.append(np.nan)
            distance.append(np.nan)
            continue
    
        # get centreline component
        centreline_select = network[(network['from_intersection_id'] == row['node_id']) 
                | (network['to_intersection_id'] == row['node_id'])]
    
        # if more than one osm node is grabbed
        if len(intersect) > 1:
            # use the closest one
            #assert intersect['control'].unique().shape[0] == 1 # if only one treatment type, assign it
            intersect = intersect.loc[[intersect.distance(row['geometry']).idxmin()]]
            #if intersect['control'].unique().shape[0] > 1:
            
        dist = intersect.distance(row['geometry']).values[0]
        
        controls.append(intersect['control'].values[0])
        street_counts.append(intersect['street_count'].values[0])
        distance.append(dist)

    # assign to dataframe
    nodes_df['osm_control'] = controls
    nodes_df['street_count'] = street_counts
    nodes_df['osm_control_distance'] = distance

    return nodes_df


nodes_df = match_stop_signs(nodes_df, lts_cycling, stop_signs, buffer = 20)

# Compare OSM and city traffic signal info

print("There are {} nodes matched to city traffic signals".format(nodes_df[~nodes_df['signal_PX'].isna()].shape[0]),
      "and {} nodes matched to OSM traffic signals".format(nodes_df[nodes_df['osm_control'] == 'traffic_signals'].shape[0]),
      "with {} nodes matched to both types of signals.".format(nodes_df[ ~(nodes_df['signal_PX'].isna()) 
    & (nodes_df['osm_control'] == 'traffic_signals')].shape[0]))

# This is a pretty high overlap rate. We're not going to use the OSM traffic signal data, but it's encouraging.

# makes sure 0 isn't a used signal ID
assert len(nodes_df[nodes_df['signal_PX'] == 0]) == 0

nodes_df['signal_PX'] = nodes_df['signal_PX'].fillna(0)
nodes_df['signal_PX'] = nodes_df['signal_PX'].astype('int')

# ## Elevation
#
# From the docs: The horizontal coordinate system of the DEM is the Universal Transverse Mercator (UTM) and covers zones 17 and 18. The horizontal datum of the DEM is the North American Datum of 1983 (NAD83).
#
# I think this is https://epsg.io/26917 or https://epsg.io/26918 (zones 17 and 18 respectively)
#
# All of Toronto is in Zone 17, so perhaps all the Toronto files are in that crs?
#
# To do / questions
# - [x] how to load the files? A: rasterio
# - [x] What is the coordinate system? A: get crs from rasterio load
# - [x] get elevation for arbitrary x, y coordinates
# - [x] Get elevation for nodes
# - [x] Get grade for segments

# Toronto is between 75 ish metres above sea level to 200 ish metres

nodes_df_elev = nodes_df.to_crs("epsg:26917")

#https://geohub.lio.gov.on.ca/maps/mnrf::greater-toronto-area-gta-digital-elevation-model-2002/about, 
#downloaded the "South West" area file "GTA2002_DEM-SW" on November 26, 2025
within_limits = []
for path in glob("../Cycling_data/route_choice/elevation/GTA2002_DEM-SW/SW/*.tif"):
    print(path)
    dataset = rasterio.open(path)
    nodata = dataset.nodata
    bounds = dataset.bounds
    # if true, tif file is to the left of our zone
    if bounds.right < nodes_df_elev['geometry'].x.min():
        print("outside limits to the west")
        dataset.close()
        continue
    # if true, tif file is to the right of our zone
    if bounds.left > nodes_df['geometry'].x.max():
        print("outside limits to the east")
        dataset.close()
        continue
    if bounds.bottom > nodes_df['geometry'].y.max():
        print("outside bounds to the north")
        dataset.close()
        continue
    if bounds.top < nodes_df['geometry'].y.min():
        print("outside bounds to the south")
        dataset.close()
        continue
    within_limits.append(path)
    dataset.close()

xvals = nodes_df_elev['geometry'].x.values
yvals = nodes_df_elev['geometry'].y.values

# +
nodeids = []
elevs = []

for path in within_limits:
    print(path)
    dataset = rasterio.open(path)
    print(dataset.crs)
    elevation = dataset.read(1)

    for i, x in tqdm(enumerate(xvals)):
        y = yvals[i]
        row, col = dataset.index(x, y)
        if row < 0 or col < 0:
            continue
        try:
            elev = elevation[row, col]
        except IndexError:
            continue
        
        nodeids.append(nodes_df_elev.iloc[i]['node_id'])
        elevs.append(elev)
    

# +
# create dataframe
elev_df = pd.DataFrame()

elev_df['node_id'] = nodeids
elev_df['elevation'] = elevs

# remove hits to no data region
elev_df = elev_df[~(elev_df['elevation'] == nodata)]
# drop duplicates
elev_df = elev_df.drop_duplicates()
# -

# each node is in there only once
assert np.all(elev_df['node_id'].value_counts() == 1)

# there are a few places that aren't matched, these fall outside the data boundaries. 
# there's nothing we can do about this with this dataset, it's just missing data
fix, ax = plt.subplots()
nodes_df[~nodes_df['node_id'].isin(elev_df['node_id'])].plot(ax = ax)
cx.add_basemap(ax = ax, crs = nodes_df.crs, source = cx.providers.CartoDB.Positron)

nodes_df = nodes_df.merge(elev_df, on = 'node_id', how = 'left')

nodes_df.to_file("data/lts_cycling_2023_nodes.geojson", index = None)

# ### Calculate grade from node elevation
#
# Enter for the direction of digitation, can calculate reverse in routing.

# +
lts_cycling['elevation_change'] = np.nan

for i, row in tqdm(lts_cycling.iterrows()):
    elevation_change = (nodes_df[nodes_df['node_id'] == row['to_intersection_id']]['elevation'].values[0] -
                         nodes_df[nodes_df['node_id'] == row['from_intersection_id']]['elevation'].values[0])

    lts_cycling.loc[i, 'elevation_change'] = elevation_change
# -

lts_cycling['grade'] = lts_cycling['elevation_change'] / lts_cycling.length

# +
fig, ax = plt.subplots(figsize = (5,3.5))

ax.hist(lts_cycling['grade'], bins = 300);
ax.set_xlim(-0.2, 0.2)

ax.set_ylabel("Number of segments")
ax.set_xlabel("Grade (fraction)")

plt.tight_layout()

plt.savefig("grade_histogram.png", dpi = 200)
# -

# A small number of segments end up with a very high grade. 
# By inspection, these are mostly short segments that go under a bridge or something

#5% of segments have a grade greater than 5%
print(lts_cycling[(lts_cycling['grade'] > 0.05)
            | (lts_cycling['grade'] < -0.05)].shape[0] / lts_cycling.shape[0])

#0.4% of segments have a grade higher than 20%.
print(lts_cycling[(lts_cycling['grade'] > 0.2)
            | (lts_cycling['grade'] < -0.2)].shape[0] / lts_cycling.shape[0])

high_grade = lts_cycling[(lts_cycling['grade'] > 0.2)
            | (lts_cycling['grade'] < -0.2)]

for i, row in high_grade.iterrows():
    # if it's an anomaly, we expect one other high segment with the opposite sign, and the rest low
    neighbour = lts_cycling[(lts_cycling['from_intersection_id'].isin([row['from_intersection_id'], 
                                                       row['to_intersection_id']]))
           | (lts_cycling['to_intersection_id'].isin([row['from_intersection_id'], 
                                                      row['to_intersection_id']]))]

# Possible enhancement: identify average grade over pairs of segments to smooth incorrect high grades.

lts_cycling.to_file("data/lts_cycling_2023_centreline_signals_elevation.geojson")

# ## Bridges
#
# We have seen indications that segments may be connected at nodes that are actually bridges and not connected. 
# - [x] Check with the bridge locations dataset.
# - [x] Check Bo's LTS network - he removed some bridges manually
# - [x] Check OSM - intersections seem to be handled more accurately.
#
# How can we remove these? 
# - [x] filter bridge dataset to remove rail bridges, culverts, and gardiner-related bridges - not in our network
# - [x] get distance from bridge locations to all network nodes - similar to traffic signals
# - [x] for lts nodes that are near bridges - check for strange elevation changes
# - [x] edits to the network to remove nodes that are bridges - delete original segments and create new segments that join the two? Need to add geometries, merge attributes, etc.

lts = read_dataframe("data/lts_cycling_2023_centreline_signals_elevation.geojson")
utm_crs = lts.estimate_utm_crs()
lts = lts.to_crs(utm_crs)

lts['length'] = lts.length

nodes_df = read_dataframe("data/lts_cycling_2023_nodes.geojson")

# downloaded 2026-01-12 from https://open.toronto.ca/dataset/bridge-structure/
bridges = read_dataframe("../Cycling_data/route_choice/bridges/bridges-structure - 4326.geojson")
bridges = bridges.to_crs(utm_crs)

# ### Get distance between lts nodes and bridge locations

# remove Gardiner and rail bridges since highway is not in our dataset
bridges_subset = bridges[~bridges['STR_USE'].isin(['Gardiner Bent', 'Rail Bridge', 'Gardiner Ramp Bent', 'Culvert'])]

# remove gardiner - gardiner is not in our network
bridges_subset = bridges_subset[~bridges_subset['LOC_DESC'].str.lower().str.contains('gardiner')]

# remove bridges over rail from investigation - rail lines not in network
bridges_subset = bridges_subset[~bridges_subset['LOC_DESC'].str.lower().str.contains("over rail")]

# don't feel like we can get rid of all the creek and river bridges since some might have trails
print(bridges_subset[bridges_subset['LOC_DESC'].str.lower().str.contains('creek')].shape)

# probably not all of these are relevant, but we can check them all 
print(bridges_subset.shape)

# loop through bridge data and get distance to nodes in lts network
node_ids = []
bridge_ids = []
no_bridge = []
distance = []
buffer = 300 # metres. The Bloor viaduct is about 500m long.
for i, row in tqdm(nodes_df.iterrows()):
    # switch the order to potentially assign multiple nodes to a signal
    intersect = bridges_subset[bridges_subset['geometry'].intersects(row['geometry'].buffer(buffer))]
    
    if len(intersect) == 0:
        no_bridge.append(row.name)
        bridge_ids.append(np.nan)
        node_ids.append(row['node_id'])
        distance.append(np.nan)
        continue

    for j, row2 in intersect.iterrows():
        bridge_ids.append(row2['OBJECTID'])
        node_ids.append(row['node_id'])
        distance.append(row2.geometry.distance(row['geometry']))

bridge_df = pd.DataFrame()
bridge_df['node_id'] = node_ids
bridge_df['bridge_id'] = bridge_ids
bridge_df['distance'] = distance

# decrease distance to 180 m based on bloor viaduct
bridge_nodes = nodes_df[nodes_df['node_id'].isin(bridge_df[bridge_df['distance'] < 175].dropna()['node_id'])]

print(bridge_nodes.shape)

# Note: I tested Bo's network and found that his network did not have many fewer nodes, so using his won't help much.

# ### For nodes identified as possible bridge nodes, check intersections

# #### download osm data

try:
    gdf_edges = read_dataframe("data/osm_edges_toronto.geojson")
    print("successfully reloaded")
except:
    # get boundary of lts network
    # osmnx needs lat long coordinate system
    toronto_boundary = lts.buffer(200).to_crs('EPSG:4326').union_all().exterior

    toronto_boundary = shapely.geometry.Polygon(toronto_boundary)

    # set download date to June 2023
    # can't tell yet how I can confirm that this date thing worked
    # https://github.com/gboeing/osmnx/blob/24d4843d3b2d4ed351a24c86e1e9e2593daa86ec/osmnx/settings.py#L96
    ox.settings.overpass_settings = '[out:json][timeout:600][date:"2023-06-20T00:00:00Z"]'
    osmfilter = ox._overpass._get_network_filter("bike")
    G_toronto = ox.graph_from_polygon(toronto_boundary, 
                                 retain_all=True,
                                truncate_by_edge=True,
                                simplify=True, # removes nodes that are not intersections or are dead ends
                                custom_filter=osmfilter)

    gdf_nodes, gdf_edges = ox.graph_to_gdfs(G_toronto)
    gdf_edges.to_file("data/osm_edges_toronto.geojson")

# Now, compare OSM and lts network, look for places where OSM doesn't intersect and LTS does. Perhaps do this after map matching?

gdf_edges = gdf_edges.to_crs(utm_crs)


# ### Overlap LTS and OSM
#
# - want best matching segment between lts and osm
# - could be the two best segments since it does both directions? Just take one for now

def get_osm_segment_match(osm_network, lts_network, buffer = 2):
    """
    Compare LTS and OSM networks, and for each LTS segment, return the OSM segment that most overlaps the LTS segment.

    Use UTM coordinate system for accurate lengths

    Inputs:
    osm_network : geodataframe of line segments from osm, downloaded by osmnx with simplify = True
    lts_network : city centreline network
    buffer : length in metres to buffer around line segments to get an accurate intersection 

    Returns:
    lts_row_ids: centreline IDs matched to OSM
    osm_row_ids: index value in osm network matched to corresponding centreline network ID
    """

    lengths = []
    osm_row_ids = []
    lts_row_ids = []
    for i, row in tqdm(lts_network.iterrows()):
        intersect = osm_network[row['geometry'].buffer(buffer).intersects(osm_network['geometry'])]
        if len(intersect) == 0:
            continue
        lengths.append(row['geometry'].buffer(buffer).intersection(intersect['geometry']).length)
        # this will always be in the index order of the osm network
        osm_row_ids.append(intersect.iloc[row['geometry'].buffer(buffer).intersection(intersect['geometry']).length.argmax()].name) # take longest intersecting segment
        lts_row_ids.append(row['centreline_id'])

    return lts_row_ids, osm_row_ids


def validate_intersection(lts_row, osm_network, lts_network):
    """
    Check whether the intersections at a segment's to_node are also there in osm
    lts_row must have its matching osm row id already defined

    Inputs:
    lts_row : a row from lts_network to test
    osm_network 
    lts_network

    Returns False if the intersection in the lts networks is NOT present in the osm network, returns True otherwise
    """

    node_id = lts_row['to_intersection_id']
    # lts segements that enter or leave the end node of that segment
    # excluding the segment itself
    lts_matches = lts_network[((lts_network['from_intersection_id'] == node_id)
                | (lts_network['to_intersection_id'] == node_id))
                & (lts_network['centreline_id'] != lts_row['centreline_id'])] # exclude self

    if len(lts_matches) == 0: # no non-self intersecting segments
        return True

    if np.all(lts_matches['osmrowid'].isna()): # no osm matches to intersecting segments
        return True

    # osm segments that connect to the osm segment that matches the row - things that intersect with the osm segment
    osm_matches = osm_network[(osm_network['u'].isin([osm_network.loc[lts_row['osmrowid']]['u'], osm_network.loc[lts_row['osmrowid']]['v']]))
        | (osm_network['v'].isin([osm_network.loc[lts_row['osmrowid']]['u'], osm_network.loc[lts_row['osmrowid']]['v']]))]

    # now check matching osm segments for all the segments in the lts match: if they don't intersect with the other osm segment, then the intersection shouldn't be there
    # but remove the original osm row in order to not get a spurious intersection
    for j, row2 in lts_matches.iterrows():
        if np.isnan(row2['osmrowid']): # no matched osm segment
            continue
        osm_matches2 = osm_network[((gdf_edges['u'].isin([osm_network.loc[row2['osmrowid']]['u'], osm_network.loc[row2['osmrowid']]['v']]))
            | (osm_network['v'].isin([osm_network.loc[row2['osmrowid']]['u'], osm_network.loc[row2['osmrowid']]['v']])))
            & (osm_network.index != lts_row['osmrowid'])] # exclude the segment that matched the original row

    #return lts_matches
    node_intersection = set(osm_matches[['u', 'v']].values.flatten()).intersection(set(osm_matches2[['u', 'v']].values.flatten()))

    return len(node_intersection) != 0 # if set is empty then they don't intersect


try:
    osm_match_df = pd.read_csv("data/lts_to_osm.csv")
except:
    # takes about 15 minutes to run the OSM matching
    lts_row_ids, osm_row_ids = get_osm_segment_match(gdf_edges, lts)

    osm_match_df = pd.DataFrame()
    osm_match_df['centreline_id'] = lts_row_ids
    osm_match_df['osm_row_index'] = osm_row_ids
    
    osm_match_df.to_csv("data/lts_to_osm.csv", index = None)

# use this to create a column that matches to osm
osm_match_dict = dict(zip(osm_match_df['centreline_id'], osm_match_df['osm_row_index']))

# assign to lts network
lts['osmrowid'] = lts['centreline_id'].map(osm_match_dict)

# #### Identify candidate nodes based on elevation change and proximity to bridge dataset

grade_threshold = 0.015

potential_bridges = []
for i, row in tqdm(lts.iterrows()):
    if np.abs(row['grade']) > grade_threshold and (row['from_intersection_id'] in list(bridge_nodes['node_id']) or row['to_intersection_id'] in list(bridge_nodes['node_id'])):
        potential_bridges.append(row['centreline_id'])

potential_bridge_nodes = lts[lts['centreline_id'].isin(potential_bridges)][['to_intersection_id', 
                                                                            'from_intersection_id']].values.flatten()

# include both from and to intersection ID
potential_bridges_expanded = lts[lts['to_intersection_id'].isin(potential_bridge_nodes)]['centreline_id']

nodelist = bridge_nodes['node_id']

# +
nodes_to_delete = []

# dry run: highlight the nodes that get flagged
for i, row in tqdm(lts[lts['centreline_id'].isin(potential_bridges_expanded)].iterrows()):

    if np.isnan(row['osmrowid']): # skip if no matched osm segment
        continue 
        
    node_id = row['to_intersection_id']

    keep_node = validate_intersection(row, gdf_edges, lts)

    if keep_node == False:
        nodes_to_delete.append(node_id)
# -

print("{} nodes were identified from a shortlist of {} as having no intersection in the corresponding OSM data".format(len(list(set(nodes_to_delete))), 
                                                                                        len(lts[lts['centreline_id'].isin(potential_bridges)]['to_intersection_id'].unique())))

# +
fig, ax = plt.subplots(figsize = (10,10))
lts.plot(ax = ax, linewidth = 0.5)

nodes_df[nodes_df['node_id'].isin(nodes_to_delete)].plot(ax = ax, color = 'red', markersize = 5)

cx.add_basemap(ax = ax, crs = utm_crs,  source = cx.providers.CartoDB.Positron)

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

plt.savefig("bridges_to_remove.png", dpi = 300)
plt.savefig("bridges_to_remove.pdf")
# -

# How to validate the shortlist of nodes to remove? Do a random spot check?

nodes_to_delete = list(set(nodes_to_delete))

print(len(nodes_to_delete))

nodes_to_delete_df = nodes_df[nodes_df['node_id'].isin(nodes_to_delete)]

# +
# perhaps we can keep only nodes in the delete list that have 4 segments - based on spot checks this seems correct
# keep nodes that have 4 segments, remove the rest from the list
# could also do it by distance from the bridge node
# also don't delete if it has a signal - probably not a bridge
# -

node_degree = []
for node in nodes_to_delete_df['node_id']:
    lts_matches = lts[((lts['from_intersection_id'] == node)
                | (lts['to_intersection_id'] == node))]
    node_degree.append(len(lts_matches))

nodes_to_delete_df['degree'] = node_degree

nodes_to_delete_subset = nodes_to_delete_df[(nodes_to_delete_df['degree'] == 4)
                                            & (nodes_to_delete_df['signal_PX'] == 0)]

print("There are {} nodes to remove after removing ones that are degree != 4 or at traffic signals.".format(len(nodes_to_delete_subset)))

# +
fig, ax = plt.subplots(figsize = (10,10))
lts.plot(ax = ax, linewidth = 0.5)

nodes_to_delete_subset.plot(ax = ax, color = 'red', markersize = 5)

cx.add_basemap(ax = ax, crs = utm_crs,  source = cx.providers.CartoDB.Positron)

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

plt.savefig("bridges_to_remove_filtered.png", dpi = 300)
plt.savefig("bridges_to_remove_filered.pdf")


# -

# #### Delete flagged nodes

def delete_non_intersecting_node(node_id, lts_network, precision = 0.01):

    """
    For a given node in lts_network, attempts to merge pairs of segments with the same name that are connected to that node and delete the node.

    Note: if desired, we could remove only one of the nodes and not merge the other two segments, since that would still effectively remove the intersection. 
    Could do that if the attributes didn't align, for instance.
    Right now there is NO checking for attribute alignment. Possibly implement this once I decide where in the pipeline it goes.
    """
    
    segments = lts_network[((lts_network['from_intersection_id'] == node_id)
                | (lts_network['to_intersection_id'] == node_id))]

    merged_centrelines = []
    to_merge_list = []

    # option 1: segment names
    # check if we're working with 2 pairs of segments with the same name
    names = segments['linear_name_full'].unique()
    try:
        assert np.all(segments['linear_name_full'].value_counts() == 2)            
    except AssertionError: # if there are two segments with the same name, merge those two, then merge the remaining
        try:
            assert np.any(segments['linear_name_full'].value_counts() == 2) 
        except: # if we can't resolve how they should be merged, then leave them alone
            print("Can't delete node {}".format(node_id))
            print(segments['linear_name_full'].unique())
            
            return lts_network, merged_centrelines # unchanged

    if len(names) == 2:
        for name in names:
            to_merge_list.append(segments[segments['linear_name_full'] == name])

    elif len(names) == 3:
        name1 = segments['linear_name_full'].value_counts()[segments['linear_name_full'].value_counts() == 2].index[0]
        to_merge_list.append(segments[segments['linear_name_full'] == name1])
        to_merge_list.append(segments[segments['linear_name_full'] != name1])
    
    shape_orig = lts_network.shape[0]

    for to_merge in to_merge_list:
        # new linestring geometry - need to convert to multilinestring first
        geom = shapely.line_merge(MultiLineString([to_merge.iloc[0]['geometry'], to_merge.iloc[1]['geometry']]))
    
        # now delete old rows from dataframe and add new one with new attributes
        lts_network = lts_network[~lts_network['centreline_id'].isin(to_merge['centreline_id'])] # delete
    
        # keep a list of which centrelines were merged
        merged_centrelines.append(to_merge['centreline_id'].values)
        
        # keep the longer of the two centreline_ids by default
        new_row = to_merge.sort_values(by = 'length', ascending = False).iloc[[0]]

        # drop the middle node that is being deleted
        new_nodes = to_merge[['from_intersection_id', 'to_intersection_id']][~(to_merge[['from_intersection_id', 'to_intersection_id']] == node_id)]
        
        # sometimes the node to delete is not in the centre and we need to flip a segment
        # if there are two nans or no nans in one of the columns, need to flip a segment
        if np.any(new_nodes.isna().sum(axis = 0) != 1):
            fnode_old = to_merge.iloc[0]['from_intersection_id']
            tnode_old = to_merge.iloc[0]['to_intersection_id']
            ind = to_merge.index[0]
            to_merge.loc[ind, 'geometry'] = to_merge.iloc[0]['geometry'].reverse() # reverse geometry
            to_merge.loc[ind, 'from_intersection_id'] = tnode_old
            to_merge.loc[ind, 'to_intersection_id'] = fnode_old
            new_nodes = to_merge[['from_intersection_id', 'to_intersection_id']][~(to_merge[['from_intersection_id', 'to_intersection_id']] == node_id)]

        # rename from and to nodes
        new_row['from_intersection_id'] = new_nodes[~new_nodes['from_intersection_id'].isna()]['from_intersection_id'].values[0]
        new_row['to_intersection_id'] = new_nodes[~new_nodes['to_intersection_id'].isna()]['to_intersection_id'].values[0]
        
        # check that node is deleted
        assert np.all(new_row[['from_intersection_id', 'to_intersection_id']] != node_id)
    
        # update geometry
        new_row['geometry'] = shapely.line_merge(MultiLineString([shapely.set_precision(to_merge.iloc[0]['geometry'], precision), 
                                                                 shapely.set_precision(to_merge.iloc[1]['geometry'], precision)]))
        new_row['length'] = new_row['geometry'].length
        
        # check that new length is sum of old length
        assert np.isclose(new_row['length'],to_merge['length'].sum(), atol=precision*2)[0] 
    
        lts_network = pd.concat([lts_network, new_row])
    
    assert lts_network.shape[0] == shape_orig - 2
    
    # option 2: check osm matches - could do this as a validation step
    # FIXME not implemented

    return lts_network, merged_centrelines
    


nodes_to_delete_subset.to_csv("bridge_nodes_2023.csv", index = None)

lts_new = lts

merged_centrelines_all = []
for node_id in tqdm(nodes_to_delete_subset['node_id']):
    lts_new, merged_centrelines = delete_non_intersecting_node(node_id, lts_new)
    merged_centrelines_all += merged_centrelines


assert np.all(lts_new.columns == lts.columns)

lts = lts_new

# ### Recalculate elevation difference and grade

lts['elevation_change_old'] = lts['elevation_change']
lts['grade_old'] = lts['grade']
lts['elevation_change'] = np.nan

lts['length'] = lts.length

for i, row in tqdm(lts.iterrows()):
    elevation_change = (nodes_df[nodes_df['node_id'] == row['to_intersection_id']]['elevation'].values[0] -
                         nodes_df[nodes_df['node_id'] == row['from_intersection_id']]['elevation'].values[0])

    lts.loc[i, 'elevation_change'] = elevation_change

lts['grade'] = lts['elevation_change'] / lts.length

# Check grade after bridge adjustments

merged_centrelines_list = np.array(merged_centrelines_all).flatten()

# +
fig, ax = plt.subplots()

ax.hist(lts[lts['centreline_id'].isin(merged_centrelines_list)]['grade_old'], bins = np.arange(-0.45, 0.35, 0.02), alpha = 0.5,
       label = 'Merged segments before merge');
ax.hist(lts[lts['centreline_id'].isin(merged_centrelines_list)]['grade'], bins = np.arange(-0.45, 0.35, 0.02), alpha = 0.5,
       label = 'Merged segments after merge');
# -

print("The median absolute grade for merged segments before merge was {}%, after merge it is {}%.".format(
    round(np.abs(lts[lts['centreline_id'].isin(merged_centrelines_list)]['grade_old']).median()*100,1),
    round(np.abs(lts[lts['centreline_id'].isin(merged_centrelines_list)]['grade']).median()*100,1)))

# grade should be the same if not in the merged list
assert np.all(np.isclose(lts[~(lts['centreline_id'].isin(merged_centrelines_list))
                & ~(lts['grade_old'].isna())]['grade_old'],
           lts[~(lts['centreline_id'].isin(merged_centrelines_list))
               & ~(lts['grade_old'].isna())]['grade'], atol = 0.00001))

# Use this file for map matching

# save file
lts.drop(columns = ['grade_old', 'elevation_change_old']).to_file("data/lts_cycling_2023_centreline_bridge_fix.geojson")

# ## Speed limit & number of lanes

lts = read_dataframe("data/lts_cycling_2023_centreline_bridge_fix.geojson")

# received from city
lanewidth = read_dataframe("../Cycling_data/route_choice/lanes/LanesWidth_Dec112025/LanesWidth_Dec112025.shp")

lanewidth = lanewidth.to_crs(utm_crs)

# remove highways
lanewidth = lanewidth[~lanewidth['FUNC_CLA_1'].isin(['Expressway'])]

# Need to account for divided segments not quite matching

# +
xmin = 6.393e5
xmax = 6.405e5
ymin = 4.8393e6
ymax = 4.840e6

fig, ax = plt.subplots(figsize = (8,8))
# some speeds and lanes have an "effective datetime" past 2023. How to handle this?
lanewidth.cx[xmin:xmax, ymin:ymax].plot(ax = ax, color = 'orange', linewidth = 2)
lts.cx[xmin:xmax, ymin:ymax].plot(ax = ax,  linewidth = 1, alpha = 0.5)

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
# -

feature_code_desc = pd.read_csv("data/network_components/feature_code_desc.csv")

# +
# this takes about 5 minutes to run
buffer = 15 #metres
# slightly faster to calculate the buffer first and use it throughout
buffered = lts.buffer(buffer)

inds = []
unique_widths = []
unique_lanes = []
oneway_segments = []
lts['number_of_lanes_city'] = np.nan
lts['road_width'] = np.nan
count = 0
for i, row in tqdm(lts[~lts['feature_code'].isin([204001, 204002])].iterrows()): # remove trails and walkways
#for i, row in tqdm(sample[~sample['feature_code'].isin([204001, 204002])].iterrows()): # remove trails and walkways
    geom = buffered.loc[i]
    segment_length = row['geometry'].length
    # if the segment is too short to effectively match, set it aside and use connecting streets if possible. 
    if segment_length < 2*buffer:
        continue
        
    intersect = lanewidth[lanewidth.intersects(geom)]
    if len(intersect) == 0:
        #print("no intersection")
        continue
    
    intersect_lengths = intersect.intersection(geom).length
    if np.all(intersect_lengths <= 2*buffer) and np.max(intersect_lengths) < 0.8*segment_length: # length of overlap is less than buffer and less than 90% overlap
        #print("no long intersection", np.max(intersect_lengths), segment_length)
        continue

    inds.append(i)
    unique_lanes.append(intersect['TRF_LANE'].unique())
    unique_widths.append(intersect['WIDTH'].unique())
    if len(intersect_lengths) == 1:
        max_intersection = intersect_lengths.index[intersect_lengths.argmax()]
        width = intersect.loc[max_intersection, 'WIDTH']
        lanes = int(intersect.loc[max_intersection, 'TRF_LANE'])
        div = 1
    else:
        # second largest and largest intersections to deal with bi-directional lanes
        max_ind2, max_ind  = np.argsort(intersect_lengths).values[-2:]

        # if second-longest overlap is 80% of the segment or more, keep both and sum
        # this data has no indication of bidirectionality
        if intersect_lengths.iloc[max_ind2] > 0.8*segment_length:
            #print('summing')
            oneway_segments.append(intersect.loc[intersect_lengths.index[[max_ind, max_ind2]], 'SECTION_ID'])
            # sum the width
            width = intersect.loc[intersect_lengths.index[[max_ind, max_ind2]], 'WIDTH'].sum()
            # SUM the number of lanes
            lanes = intersect.loc[intersect_lengths.index[[max_ind, max_ind2]], 'TRF_LANE'].sum()
            div = 2 # for comparison to Bo's code which uses a div code to calculate number of lanes in both directions
        # feels like this could be written more efficiently with the if/else
        else: # otherwise just take the longest segment
            max_intersection = intersect_lengths.index[max_ind]
            width = intersect.loc[max_intersection, 'WIDTH']
            lanes = int(intersect.loc[max_intersection, 'TRF_LANE'])
            div = 1

    lts.loc[i, 'road_width'] = width
    lts.loc[i, 'number_of_lanes_city'] = lanes
    lts.loc[i, 'divided'] = div
    count += 1


# -

# Run this iteratively until the NAs stop getting filled in. Basically can fill in using neighbouring sections iteratively.

def fill_lane_gaps(centreline):
    """
    Iteratively assigns neighbouring road width and lanes to segments until the number of missing segments stops going down.
    """
    
    for i, row in tqdm(centreline[(~centreline['feature_code'].isin([204001, 204002]))
                            & (centreline['number_of_lanes_city'].isna())].iterrows()):
        to_street = centreline.loc[centreline['from_intersection_id'] == row['to_intersection_id']]
        from_street = centreline.loc[centreline['to_intersection_id'] == row['from_intersection_id']]
    
        neighbouring_streets = pd.concat([to_street, from_street])
        
        # if it's a simple missing link and values on either side are the same:
        if len(to_street) == 1 and len(from_street) == 1 and np.all(to_street[['road_width', 'number_of_lanes_city']].values 
                                                                    == from_street[['road_width', 'number_of_lanes_city']].values):
            centreline.loc[i, 'road_width'] = to_street['road_width'].values[0]
            centreline.loc[i, 'number_of_lanes_city'] = to_street['number_of_lanes_city'].values[0]
    
        # else if only one value is present on all neighbouring streets, assign it
        elif len(neighbouring_streets[['road_width', 'number_of_lanes_city']].dropna().value_counts()) == 1:
            centreline.loc[i, 'road_width'] = neighbouring_streets['road_width'].dropna().unique()[0]
            centreline.loc[i, 'number_of_lanes_city'] = neighbouring_streets['number_of_lanes_city'].dropna().unique()[0]
    
        else:
            matching_class = neighbouring_streets[neighbouring_streets['feature_code'] == row['feature_code']]
    
            if len(matching_class[['road_width', 'number_of_lanes_city']].dropna().value_counts()) == 1:
                centreline.loc[i, 'road_width'] = matching_class['road_width'].dropna().unique()[0]
                centreline.loc[i, 'number_of_lanes_city'] = matching_class['number_of_lanes_city'].dropna().unique()[0]
    
            else: # assign max width of matching segments
                centreline.loc[i, 'road_width'] = matching_class['road_width'].dropna().max()
                centreline.loc[i, 'number_of_lanes_city'] = matching_class['number_of_lanes_city'].dropna().max()

    return centreline


# +
nan_len_orig = lts.shape[0] # just needs to be a high number initially

nan_len = lts[(~lts['feature_code'].isin([204001, 204002]))
                            & (lts['number_of_lanes_city'].isna())].shape[0]

while nan_len_orig - nan_len > 0:
    print(nan_len)
    nan_len_orig = nan_len
    lts = fill_lane_gaps(lts)
    nan_len = lts[(~lts['feature_code'].isin([204001, 204002]))
                            & (lts['number_of_lanes_city'].isna())].shape[0]

# +
fig, axs = plt.subplots(1,2, figsize = (11,3.5))

xmin = 6.38e5
xmax = 6.42e5
ymin = 4.839e6
ymax = 4.8425e6

divider = make_axes_locatable(axs[1])
cax = divider.append_axes("right", size="5%", pad=0.1)

#centreline[~centreline['feature_code_desc'].isin(['Trail', 'Walkway'])].plot(ax = ax, alpha = 0.5, color ='k')
lanewidth.cx[xmin:xmax, ymin:ymax].plot(ax = axs[0], column = 'TRF_LANE', legend = True, cax = cax, 
                                                   legend_kwds={"label": "Lanes"
                                                               }, vmin = 1, vmax = 6)

lts[~lts['feature_code'].isin([204001, 204002])].cx[xmin:xmax, ymin:ymax].plot(ax = axs[1], 
                                                                                         column = 'number_of_lanes_city', vmin = 1, vmax = 6 )


cx.add_basemap(ax = axs[0], crs = lts.crs, source = cx.providers.CartoDB.Positron)
cx.add_basemap(ax = axs[1], crs = lts.crs, source = cx.providers.CartoDB.Positron)

axs[0].set_title("City lanewidth network")

axs[1].set_title("Centreline network")

for ax in axs:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()

plt.savefig("city_lanes_matching_comparison_east.png", dpi = 300)

# +
fig, axs = plt.subplots(1,2, figsize = (11,3.5))

xmin = 6.18e5
xmax = 6.22e5
ymin = 4.830e6
ymax = 4.8335e6

divider = make_axes_locatable(axs[1])
cax = divider.append_axes("right", size="5%", pad=0.1)

#centreline[~centreline['feature_code_desc'].isin(['Trail', 'Walkway'])].plot(ax = ax, alpha = 0.5, color ='k')
lanewidth.cx[xmin:xmax, ymin:ymax].plot(ax = axs[0], column = 'TRF_LANE', legend = True, cax = cax, 
                                                   legend_kwds={"label": "Lanes"
                                                               }, vmin = 1, vmax = 6)

lts[~lts['feature_code'].isin([204001, 204002])].cx[xmin:xmax, ymin:ymax].plot(ax = axs[1], 
                                                                                         column = 'number_of_lanes_city', vmin = 1, vmax = 6 )


cx.add_basemap(ax = axs[0], crs = lts.crs, source = cx.providers.CartoDB.Positron)
cx.add_basemap(ax = axs[1], crs = lts.crs, source = cx.providers.CartoDB.Positron)

axs[0].set_title("City lanewidth network")

axs[1].set_title("Centreline network")

for ax in axs:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()

plt.savefig("city_lanes_matching_comparison_west.png", dpi = 300)

# +
fig, axs = plt.subplots(1,2, figsize = (11,3.5))

xmin = 6.22e5
xmax = 6.26e5
ymin = 4.832e6
ymax = 4.8355e6

divider = make_axes_locatable(axs[1])
cax = divider.append_axes("right", size="5%", pad=0.1)

#centreline[~centreline['feature_code_desc'].isin(['Trail', 'Walkway'])].plot(ax = ax, alpha = 0.5, color ='k')
lanewidth.cx[xmin:xmax, ymin:ymax].plot(ax = axs[0], column = 'TRF_LANE', legend = True, cax = cax, 
                                                   legend_kwds={"label": "Lanes"
                                                               }, vmin = 1, vmax = 6)

lts[~lts['feature_code'].isin([204001, 204002])].cx[xmin:xmax, ymin:ymax].plot(ax = axs[1], 
                                                                                         column = 'number_of_lanes_city', vmin = 1, vmax = 6 )


cx.add_basemap(ax = axs[0], crs = lts.crs, source = cx.providers.CartoDB.Positron)
cx.add_basemap(ax = axs[1], crs = lts.crs, source = cx.providers.CartoDB.Positron)

axs[0].set_title("City lanewidth network")

axs[1].set_title("Centreline network")

for ax in axs:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()

plt.savefig("city_lanes_matching_comparison_centrewest.png", dpi = 300)
# -

# ### Ontario Road Network
#
# https://geohub.lio.gov.on.ca/datasets/mnrf::ontario-road-network-orn-road-net-element/about downloaded October 21, 2025

# trim to just study area
path = "../Cycling_data/route_choice/ORNELEM"
try:
    orn_toronto = read_dataframe("{}/orn_toronto.geojson".format(path))
except:
    orn_geog = read_dataframe("{}/LIO-2025-10-03/ORN_ROAD_NET_ELEMENT.shp".format(path))
    toronto_boundary = centreline.union_all().convex_hull
    orn_toronto = orn_geog[orn_geog.to_crs(utm_crs).intersects(toronto_boundary)]
    orn_toronto.to_file("{}/orn_toronto.geojson".format(path))

orn_toronto = orn_toronto.to_crs(utm_crs)

speed_limits = read_dataframe("{}/LIO-2025-10-03/ORN_SPEED_LIMIT.csv".format(path))

number_of_lanes = read_dataframe("{}/LIO-2025-10-03/ORN_NUMBER_OF_LANES.csv".format(path))

road_class = read_dataframe("{}/LIO-2025-10-03/ORN_ROAD_CLASS.csv".format(path))

speed_limits['ORN_ROAD_NET_ELEMENT_ID'] = speed_limits['ORN_ROAD_NET_ELEMENT_ID'].astype('int32')

speed_limits = speed_limits[speed_limits['ORN_ROAD_NET_ELEMENT_ID'].isin(orn_toronto['OGF_ID'])]

number_of_lanes['ORN_ROAD_NET_ELEMENT_ID'] = number_of_lanes['ORN_ROAD_NET_ELEMENT_ID'].astype('int32')

number_of_lanes = number_of_lanes[number_of_lanes['ORN_ROAD_NET_ELEMENT_ID'].isin(orn_toronto['OGF_ID'])]

road_class['ORN_ROAD_NET_ELEMENT_ID'] = road_class['ORN_ROAD_NET_ELEMENT_ID'].astype('int32')

road_class = road_class[road_class['ORN_ROAD_NET_ELEMENT_ID'].isin(orn_toronto['OGF_ID'])]

# +
orn_toronto = orn_toronto.merge(number_of_lanes[['ORN_ROAD_NET_ELEMENT_ID',
       'NUMBER_OF_LANES', 'EFFECTIVE_DATETIME',
       'SYSTEM_DATETIME']], left_on = 'OGF_ID', right_on = 'ORN_ROAD_NET_ELEMENT_ID', how = 'left')

orn_toronto = orn_toronto.merge(speed_limits[['ORN_ROAD_NET_ELEMENT_ID',
       'SPEED_LIMIT', 'EFFECTIVE_DATETIME',
       'SYSTEM_DATETIME']], on = 'ORN_ROAD_NET_ELEMENT_ID', how = 'left', suffixes=['_lanes', '_speed'])

orn_toronto = orn_toronto.merge(road_class[['ORN_ROAD_NET_ELEMENT_ID',
       'ROAD_CLASS', 'AGENCY_NAME']], on = 'ORN_ROAD_NET_ELEMENT_ID', how = 'left')
# -

# just Toronto island basically
orn_toronto = orn_toronto[~orn_toronto['SPEED_LIMIT'].isna()]

orn_toronto['SPEED_LIMIT'] = orn_toronto['SPEED_LIMIT'].astype('int')
orn_toronto['NUMBER_OF_LANES'] = orn_toronto['NUMBER_OF_LANES'].astype('int')

# remove highways
orn_toronto = orn_toronto[~orn_toronto['ROAD_CLASS'].isin(['Freeway', 'Expressway / Highway'])]

# ### Calculate intersection
#
# This is a little finicky. They overlap well, but not exactly.
#
# Some centreline segments are so short that they are difficult to match. Check adjacent segments?
#
# Should we also compare the angles of the segments to see if they match?
#
#
#
# Procedure:
# - for each centreline segment, buffer by ~5 metres (can test)
# - get intersecting ORN segments
# - if no intersecting segments are longer than ~2x buffer, reject match. (There are centreline segments that are e.g. paths with no ORN element)
# - if all intersecting segments have the same number of lanes / speed limit, assign this. 
# - if an intersecting ORN segment is close in length to the centreline segment, choose it.
# - if one ORN segment is much longer of a match, choose it.

# +
xmin = 6.33e5
xmax = 6.4e5
ymin = 4.836e6
ymax = 4.840e6

fig, ax = plt.subplots(figsize = (8,8))
# some speeds and lanes have an "effective datetime" past 2023. How to handle this?
orn_toronto[orn_toronto['EFFECTIVE_DATETIME_speed'].str[:4].astype('int') > 2023].cx[xmin:xmax, ymin:ymax].plot(ax = ax)

cx.add_basemap(ax = ax, crs = orn_toronto.crs, source = cx.providers.CartoDB.Positron)

# +
# this takes about 5 minutes to run
buffer = 15 #metres
# slightly faster to calculate the buffer first and use it throughout
buffered = lts.buffer(buffer)

inds = []
unique_speeds = []
unique_lanes = []
lts['speed_limit'] = np.nan
lts['number_of_lanes_orn'] = np.nan
lts['divided_orn'] = np.nan # for comparison to Bo's code
count = 0
for i, row in tqdm(lts[~lts['feature_code'].isin([204001, 204002])].iterrows()): # remove Trail and Walkway

    geom = buffered.loc[i]
    segment_length = row['geometry'].length
    # if the segment is too short to effectively match, set it aside and use connecting streets if possible. 
    if segment_length < 2*buffer:
        continue
        
    intersect = orn_toronto[orn_toronto.intersects(geom)]
    if len(intersect) == 0:
        #print("no intersection")
        continue
    
    intersect_lengths = intersect.intersection(geom).length
    if np.all(intersect_lengths <= 2*buffer) and np.max(intersect_lengths) < 0.8*segment_length: # length of overlap is less than buffer and less than 90% overlap
        #print("no long intersection", np.max(intersect_lengths), segment_length)
        continue

    inds.append(i)
    unique_speeds.append(intersect['SPEED_LIMIT'].unique())
    unique_lanes.append(intersect['NUMBER_OF_LANES'].unique())
    if len(intersect_lengths) == 1:
        max_intersection = intersect_lengths.index[intersect_lengths.argmax()]
        speed = intersect.loc[max_intersection, 'SPEED_LIMIT']
        lanes = int(intersect.loc[max_intersection, 'NUMBER_OF_LANES'])
        div = 1
    else:
        # second largest and largest intersections to deal with bi-directional lanes
        max_ind2, max_ind  = np.argsort(intersect_lengths).values[-2:]
        # if overlaps are both larger than the buffer and segments are not bidirectional, keep both and sum lanes
        if np.all(intersect_lengths.iloc[[max_ind, max_ind2]] > 2*buffer) and np.all(intersect.iloc[[max_ind2, max_ind]]['DIRECTION'] != 'Both'):
            # use MAX speed limit of matching segments
            speed = intersect.loc[intersect_lengths.index[[max_ind, max_ind2]], 'SPEED_LIMIT'].max()
            # SUM the number of lanes
            lanes = intersect.loc[intersect_lengths.index[[max_ind, max_ind2]], 'NUMBER_OF_LANES'].sum()
            div = 2 # for comparison to Bo's code which uses a div code to calculate number of lanes in both directions
        # feels like this could be written more efficiently with the if/else
        else: # otherwise just take the longest segment
            max_intersection = intersect_lengths.index[max_ind]
            speed = intersect.loc[max_intersection, 'SPEED_LIMIT']
            lanes = int(intersect.loc[max_intersection, 'NUMBER_OF_LANES'])
            div = 1

    lts.loc[i, 'speed_limit'] = speed
    lts.loc[i, 'number_of_lanes_orn'] = lanes
    lts.loc[i, 'divided_orn'] = div
    count += 1
# -

# ### Now fill in small gaps
#
# For unmatched centreline segments, look at neighbouring segments and assign their speed / lanes info.
#

# if this fails, it means that zero speeds were assigned in the above step and something has gone wrong
# most likely thing is a coordinate system mismatch, check that both datasets are using the same CRS
# can also plot small sections of each map to debug
assert lts[(~lts['feature_code'].isin([204001, 204002]))
                            & (lts['speed_limit'].isna())].shape[0] < lts.shape[0]

lts[(~lts['feature_code'].isin([204001, 204002]))
                            & (lts['speed_limit'].isna())].shape


# Run this iteratively until the NAs stop getting filled in.

def fill_speed_gaps(centreline):
    """
    Iteratively assigns neighbouring speed limit and lanes to segments until the number of missing segments stops going down.
    """
    
    for i, row in tqdm(centreline[(~centreline['feature_code'].isin([204001, 204002]))
                            & (centreline['speed_limit'].isna())].iterrows()):
        to_street = centreline.loc[centreline['from_intersection_id'] == row['to_intersection_id']]
        from_street = centreline.loc[centreline['to_intersection_id'] == row['from_intersection_id']]
    
        neighbouring_streets = pd.concat([to_street, from_street])
        
        # if it's a simple missing link and speeds on either side are the same:
        if len(to_street) == 1 and len(from_street) == 1 and np.all(to_street[['speed_limit', 'number_of_lanes_orn']].values 
                                                                    == from_street[['speed_limit', 'number_of_lanes_orn']].values):
            centreline.loc[i, 'speed_limit'] = to_street['speed_limit'].values[0]
            centreline.loc[i, 'number_of_lanes_orn'] = to_street['number_of_lanes_orn'].values[0]
    
        # else if only one speed limit is present on all neighbouring streets, assign it
        elif len(neighbouring_streets[['speed_limit', 'number_of_lanes_orn']].dropna().value_counts()) == 1:
            centreline.loc[i, 'speed_limit'] = neighbouring_streets['speed_limit'].dropna().unique()[0]
            centreline.loc[i, 'number_of_lanes_orn'] = neighbouring_streets['number_of_lanes_orn'].dropna().unique()[0]
    
        else:
            matching_class = neighbouring_streets[neighbouring_streets['feature_code'] == row['feature_code']]
    
            if len(matching_class[['speed_limit', 'number_of_lanes_orn']].dropna().value_counts()) == 1:
                centreline.loc[i, 'speed_limit'] = matching_class['speed_limit'].dropna().unique()[0]
                centreline.loc[i, 'number_of_lanes_orn'] = matching_class['number_of_lanes_orn'].dropna().unique()[0]
    
            else: # assign max speed of matching segments
                centreline.loc[i, 'speed_limit'] = matching_class['speed_limit'].dropna().max()
                centreline.loc[i, 'number_of_lanes_orn'] = matching_class['number_of_lanes_orn'].dropna().max()

    return centreline


# +
nan_len_orig = lts.shape[0] # just needs to be a high number initially

nan_len = lts[(~lts['feature_code'].isin([204001, 204002]))
                            & (lts['speed_limit'].isna())].shape[0]

while nan_len_orig - nan_len > 0:
    print(nan_len)
    nan_len_orig = nan_len
    lts = fill_speed_gaps(lts)
    nan_len = lts[(~lts['feature_code'].isin([204001, 204002]))
                            & (lts['speed_limit'].isna())].shape[0]

# +
fig, axs = plt.subplots(1,2, figsize = (11,3.5))

xmin = 6.37e5
xmax = 6.4e5
ymin = 4.838e6
ymax = 4.840e6

divider = make_axes_locatable(axs[1])
cax = divider.append_axes("right", size="5%", pad=0.1)

#centreline[~centreline['feature_code_desc'].isin(['Trail', 'Walkway'])].plot(ax = ax, alpha = 0.5, color ='k')
orn_toronto.cx[xmin:xmax, ymin:ymax].plot(ax = axs[0], column = 'SPEED_LIMIT', legend = True, cax = cax, 
                                                   legend_kwds={"label": "Speed limit"
                                                               }, vmin = 30, vmax = 60)

# remove trails and walkways
lts[~lts['feature_code'].isin([204001, 204002])].cx[xmin:xmax, ymin:ymax].plot(ax = axs[1], 
                                                                                         column = 'speed_limit', vmin = 30, vmax = 60 )


cx.add_basemap(ax = axs[0], crs = lts.crs, source = cx.providers.CartoDB.Positron)
cx.add_basemap(ax = axs[1], crs = lts.crs, source = cx.providers.CartoDB.Positron)

axs[0].set_title("Ontario Road Network")

axs[1].set_title("Centreline network")

for ax in axs:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()

plt.savefig("speed_limit_matching_comparison_east.png", dpi = 300)

# +
fig, axs = plt.subplots(1,2, figsize = (11,3.5))

xmin = 6.30e5
xmax = 6.35e5
ymin = 4.840e6
ymax = 4.844e6

vmin = 30
vmax = 60

divider = make_axes_locatable(axs[1])
cax = divider.append_axes("right", size="5%", pad=0.1)

#centreline[~centreline['feature_code_desc'].isin(['Trail', 'Walkway'])].plot(ax = ax, alpha = 0.5, color ='k')
orn_toronto.cx[xmin:xmax, ymin:ymax].plot(ax = axs[0], column = 'SPEED_LIMIT', legend = True, cax = cax, 
                                                   legend_kwds={"label": "Speed limit"
                                                               }, vmin = vmin, vmax = vmax)

lts[~lts['feature_code'].isin([204001, 204002])].cx[xmin:xmax, ymin:ymax].plot(ax = axs[1], 
                                                                                         column = 'speed_limit', vmin = vmin, vmax = vmax)

cx.add_basemap(ax = axs[0], crs = lts.crs, source = cx.providers.CartoDB.Positron)
cx.add_basemap(ax = axs[1], crs = lts.crs, source = cx.providers.CartoDB.Positron)
               
axs[0].set_title("Ontario Road Network")

axs[1].set_title("Centreline network")

for ax in axs:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()


plt.savefig("speed_limit_matching_comparison_centre.png", dpi = 300)

# +
fig, axs = plt.subplots(1,2, figsize = (11,3.5))


xmin = 6.22e5
xmax = 6.27e5
ymin = 4.840e6
ymax = 4.844e6

vmin = 30
vmax = 80

divider = make_axes_locatable(axs[1])
cax = divider.append_axes("right", size="5%", pad=0.1)

#centreline[~centreline['feature_code_desc'].isin(['Trail', 'Walkway'])].plot(ax = ax, alpha = 0.5, color ='k')
orn_toronto.cx[xmin:xmax, ymin:ymax].plot(ax = axs[0], column = 'SPEED_LIMIT', legend = True, cax = cax, 
                                                   legend_kwds={"label": "Speed limit"
                                                               }, vmin = vmin, vmax = vmax)

lts[~lts['feature_code'].isin([204001, 204002])].cx[xmin:xmax, ymin:ymax].plot(ax = axs[1], 
                                                                                         column = 'speed_limit', vmin = vmin, vmax = vmax)


cx.add_basemap(ax = axs[0], crs = lts.crs, source = cx.providers.CartoDB.Positron)
cx.add_basemap(ax = axs[1], crs = lts.crs, source = cx.providers.CartoDB.Positron)
               
axs[0].set_title("Ontario Road Network")

axs[1].set_title("Centreline network")

for ax in axs:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()


plt.savefig("speed_limit_matching_comparison_west.png", dpi = 300)

# +
fig, axs = plt.subplots(1,2, figsize = (10,3.5))


xmin = 6.12e5
xmax = 6.17e5
ymin = 4.837e6
ymax = 4.841e6

vmin = 30
vmax = 80

divider = make_axes_locatable(axs[1])
cax = divider.append_axes("right", size="5%", pad=0.1)

#centreline[~centreline['feature_code_desc'].isin(['Trail', 'Walkway'])].plot(ax = ax, alpha = 0.5, color ='k')
orn_toronto.cx[xmin:xmax, ymin:ymax].plot(ax = axs[0], column = 'SPEED_LIMIT', legend = True, cax = cax, 
                                                   legend_kwds={"label": "Speed limit"
                                                               }, vmin = vmin, vmax = vmax)

lts[~lts['feature_code'].isin([204001, 204002])].cx[xmin:xmax, ymin:ymax].plot(ax = axs[1], 
                                                                                         column = 'speed_limit', vmin = vmin, vmax = vmax)


cx.add_basemap(ax = axs[0], crs = lts.crs, source = cx.providers.CartoDB.Positron)
cx.add_basemap(ax = axs[1], crs = lts.crs, source = cx.providers.CartoDB.Positron)
               
axs[0].set_title("Ontario Road Network")

axs[1].set_title("Centreline network")

for ax in axs:
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([])
    ax.set_xticks([])

plt.tight_layout()


plt.savefig("speed_limit_matching_comparison_airport.png", dpi = 300)
# -

# This all looks reasonable, and most of the missing ones are Laneway or Other roads, so very minor

lts.to_file("data/lts_cycling_2023_centreline_lanes_speed.geojson")

# ### Fill in missing lts data. Most of the missing edges seem to be trails, these should be LTS 1.
# - Use Bo's flow chart (lts_decision_tree.png), functions modified from https://github.com/mbonsma/LTS-OSM/blob/main/lts_functions.py,
# - these are the same as in github.com/mbonsma/lts_calculator

lts_cycling = read_dataframe("data/lts_cycling_2023_centreline_lanes_speed.geojson")

feature_code_desc = pd.read_csv("data/network_components/feature_code_desc.csv")

lts_cycling = lts_cycling.merge(feature_code_desc, on = 'feature_code', how = 'left')


def is_separated(gdf, feature_col, infra_col):
    """
    Assign LTS 1 to feature codes 'Trail' and 'Walkway'
    Assign LTS 1 to separated cycling infrastructure
    """

    # assign LTS 1 to trails
    gdf.loc[(gdf['lts'].isna()) & (gdf[feature_col].isin(['Trail', 'Walkway'])), 'lts'] = 1

    # assign LTS 1 to cycle tracks, trails, park road, contraflow bike lane
    gdf.loc[(gdf['lts'].isna())
                & (gdf[infra_col].isin(['Cycle Track', 'Bi-Directional Cycle Track',
                                                    'Multi-Use Trail', 'Multi-Use Trail - Boulevard',
                                                   'Park Road'])), 'lts'] = 1

    return gdf


lts_cycling = is_separated(lts_cycling, 'feature_code_desc', 'INFRA_HIGH')


def bike_lane_with_parking(gdf, lane_column, speed_column):
    """
    If segments have bike lanes and parking
    Caution: this select procedure will overwrite whatever dataframe you put in,
    Only run this on the subset with parking and bike lanes.
    """

    conditions = [
        (gdf[lane_column] <= 2) & (gdf[speed_column] <= 40),
        (gdf[lane_column] <= 2) & (gdf[speed_column] <= 50),
        (gdf[speed_column] <= 56),
        (gdf[lane_column].isna()) | (gdf[speed_column].isna())]

    # lts values for each condition
    values = [1, 2, 3, np.nan]
    gdf['lts'] = np.select(conditions, values, default=4)

    return gdf
    


# +
bl_with_parking = lts_cycling.loc[(lts_cycling['lts'].isna())
                & (lts_cycling['INFRA_HIGH'].isin(['Bike Lane', 'Bike Lane - Contraflow']))
                & (lts_cycling['with_parki'] == 1)]

bl_with_parking = bike_lane_with_parking(bl_with_parking, 'number_of_lanes_city', 'speed_limit')

# update lts
lts_cycling.loc[bl_with_parking.index, 'lts'] = bl_with_parking['lts']


# -

def bike_lane_without_parking(gdf, lane_column, speed_column):
    """
    If segments have bike lanes and no parking
    Caution: this select procedure will overwrite whatever dataframe you put in,
    Only run this on the subset with no parking and bike lanes.
    """

    conditions = [
        (gdf[lane_column] <= 2) & (gdf[speed_column] <= 50),
        (gdf[lane_column] <= 4) & (gdf[speed_column] <= 56),
        (gdf[lane_column] > 4) & (gdf[speed_column] <= 56),
        (gdf[lane_column].isna()) | (gdf[speed_column].isna())]

    # lts values for each condition
    values = [1, 2, 3, np.nan]
    gdf['lts'] = np.select(conditions, values, default=4)

    return gdf


# +
bl_without_parking = lts_cycling.loc[(lts_cycling['lts'].isna())
                & (lts_cycling['INFRA_HIGH'].isin(['Bike Lane', 'Bike Lane - Contraflow']))
                & (lts_cycling['with_parki'] == 0)]

bl_without_parking = bike_lane_without_parking(bl_without_parking, 'number_of_lanes_city', 'speed_limit')

# update lts
lts_cycling.loc[bl_without_parking.index, 'lts'] = bl_without_parking['lts']

# +
# new segments that don't have parking specified, assume parking (higher standard)

bl_with_parking = lts_cycling.loc[(lts_cycling['lts'].isna())
                & (lts_cycling['INFRA_HIGH'].isin(['Bike Lane', 'Bike Lane - Contraflow']))]

bl_with_parking = bike_lane_with_parking(bl_with_parking, 'number_of_lanes_city', 'speed_limit')

# update lts
lts_cycling.loc[bl_with_parking.index, 'lts'] = bl_with_parking['lts']
# -

print(lts_cycling[(lts_cycling['lts'].isna())]['INFRA_HIGH'].value_counts())


# Road class / speed / number of lanes:
# - local: low speeds and under 2500 vehicles daily volume and are typically found in residential areas.
# - Collector roads, which feature medium travel speeds and support traffic movement for between 2500 and 8000 vehicles daily between local roads and arterial roads.
# - Arterial roads, which feature traffic speeds of at least 40 km/h, daily traffic volumes of over 8000 vehicles, and exist primarily to move traffic across longer distances.

def mixed_traffic(gdf, lane_column, speed_column, road_class_col):
    """
    If segments have no bike infrastructure
    Caution: this select procedure will overwrite whatever dataframe you put in,
    Only run this on the subset of interest.
    """
    conditions = [
        (gdf[lane_column] <= 3) & (gdf[speed_column] <= 40) & (gdf[road_class_col].isin(['Local', 'Pending', 'Other', 'Access Road'])),
        (gdf[lane_column] <= 3) & (gdf[speed_column] <= 40), # not in those road classes                                                       
        (gdf[lane_column] <= 3) & (gdf[speed_column] <= 50) & (gdf[road_class_col].isin(['Local', 'Pending', 'Other', 'Access Road'])),
        (gdf[lane_column] <= 3) & (gdf[speed_column] <= 50),
        (gdf[lane_column] <= 5) & (gdf[speed_column] <= 40),
        (gdf[lane_column].isna()) | (gdf[speed_column].isna())]

    # lts values for each condition
    values = [1, 2, 2, 3, 3, np.nan]
    gdf['lts'] = np.select(conditions, values, default=4)

    return gdf



# +
mixed = lts_cycling[(lts_cycling['lts'].isna())]

mixed = mixed_traffic(mixed, 'number_of_lanes_city', 'speed_limit', 'feature_code_desc')

# update lts
lts_cycling.loc[mixed.index, 'lts'] = mixed['lts']
# -

# Sharrows are ignored by LTS. Assign the rest by neighbouring LTS if possible, or by road class.
#
# Either use the only LTS label, or the max

for street in lts_cycling[lts_cycling['lts'].isna()].drop_duplicates(subset = 'linear_name_full')['linear_name_full']:
    # look at the same street's already-labeled sections
    possible_lts_vals = lts_cycling[(lts_cycling['linear_name_full'] == street)]['lts'].unique()
    possible_lts_vals = possible_lts_vals[~np.isnan(possible_lts_vals)]

    if len(possible_lts_vals) >= 1: 
        print(street, possible_lts_vals)
        lts_cycling.loc[(lts_cycling['lts'].isna())
                & (lts_cycling['linear_name_full'] == street), 'lts'] = max(possible_lts_vals)

# assign Bredonhill Crt lts 1
lts_cycling.loc[(lts_cycling['lts'].isna())
           & (lts_cycling['linear_name'] == 'Bredonhill'), 'lts'] = 1

# assign Bridletowne lts 1
lts_cycling.loc[(lts_cycling['lts'].isna())
           & (lts_cycling['linear_name'] == '10 Bridletowne'), 'lts'] = 1

# assign Brixton Way lts 1
lts_cycling.loc[(lts_cycling['lts'].isna())
           & (lts_cycling['linear_name'] == 'Brixton'), 'lts'] = 1

# assign Vetiver lts 2
lts_cycling.loc[(lts_cycling['lts'].isna())
           & (lts_cycling['linear_name'] == 'Vetiver'), 'lts'] = 2

# assign remaining lts 4
lts_cycling.loc[(lts_cycling['lts'].isna()), 'lts'] = 4

# ### Add intersection LTS
#
# See: https://github.com/mbonsma/LTS-OSM/blob/main/LTS_OSM.py and https://github.com/mbonsma/lts_calculator/blob/main/compare_2025_lts.py

nodes_df = read_dataframe("data/lts_cycling_2023_nodes.geojson")

nodes_df['osm_control'] = nodes_df['osm_control'].fillna("")

# drop nodes that are no longer in the network
nodes_df = nodes_df[nodes_df['node_id'].isin(np.unique(lts_cycling[['from_intersection_id', 'to_intersection_id']].values.flatten()))]

# some indices were duplicated, causing issues
nodes_df = nodes_df.reset_index()

# +
nodes_df['intersection_lts'] = np.nan
nodes_df['intersection_lts_message'] = np.nan
nodes_df['intersection_lts_message'] = nodes_df['intersection_lts_message'].astype('object')

for i, row in tqdm(nodes_df.iterrows()):
    node = row['node_id']
    # any edge to or from this node
    edges = lts_cycling[(lts_cycling['from_intersection_id'] == node)
            | (lts_cycling['to_intersection_id'] == node)]
    signal = row['signal_PX']
    control = row['osm_control']
    max_lts = edges['lts'].max()
    node_lts = int(max_lts) # set to max of intersecting roads as default
    message = "Node LTS is max intersecting LTS"
    if node_lts > 2:
        if signal != 0: # then is traffic signal
            node_lts = 2
            message = "LTS 3-4 with traffic signals"
    elif node_lts <= 2:
        if signal != 0 or control == 'stopall': # use only all-way stops
            node_lts = 1
            message = "LTS 1-2 with traffic signals or stop"

    nodes_df.loc[i, 'intersection_lts'] = node_lts
    nodes_df.loc[i, 'intersection_lts_message'] = message
# -

nodes_df['intersection_lts_message'].value_counts()

nodes_df.drop(columns = ['index']).to_file("data/lts_cycling_2023_nodes_w_lts.geojson")

# ## Add signals, stop signs, intersection stress as edge attribute

# For traffic control and other node features, indicate these as an edge attribute combined with edge directionality
#
# i.e. for the network we have now where each edge is present only once, make two columns for each attribute: node attributes at the end in the direction of digitization, and node attributes at the other end.

stop_all = nodes_df[nodes_df['osm_control'] == 'stopall']

node_to_sig = dict(zip(nodes_df.dropna(subset = 'signal_PX')['node_id'], nodes_df.dropna(subset = 'signal_PX')['signal_PX']))
node_to_osm_control = dict(zip(nodes_df.dropna(subset = 'osm_control')['node_id'], nodes_df.dropna(subset = 'osm_control')['osm_control']))
node_to_int_lts = dict(zip(nodes_df.dropna(subset = 'intersection_lts')['node_id'], nodes_df.dropna(subset = 'intersection_lts')['intersection_lts']))

# +
lts_cycling['signal_PX_from'] = lts_cycling['from_intersection_id'].map(node_to_sig)
lts_cycling['signal_PX_to'] = lts_cycling['to_intersection_id'].map(node_to_sig)
lts_cycling['osm_control_from'] = lts_cycling['from_intersection_id'].map(node_to_osm_control)
lts_cycling['osm_control_to'] = lts_cycling['to_intersection_id'].map(node_to_osm_control)

# intersection stress
lts_cycling['intersection_lts_from'] = lts_cycling['from_intersection_id'].map(node_to_int_lts)
lts_cycling['intersection_lts_to'] = lts_cycling['to_intersection_id'].map(node_to_int_lts)
# -

# this should be empty under current rules
lts_cycling[(lts_cycling['intersection_lts_to'] == 1)
            & (lts_cycling['lts'] > 2)][['linear_name_full', 'from_intersection_id', 'to_intersection_id', 'lts', 'signal_PX_to', 'intersection_lts_from',
                                         'intersection_lts_to']]


lts_cycling.drop(columns = 'feature_code_desc').to_file("data/lts_cycling_2023_centreline_lanes_signals_elevation.geojson")

from functions import lts_colour

lts_cycling = lts_colour(lts_cycling)

int_id = 13464653

# +
fig, ax = plt.subplots()

df = lts_cycling[(lts_cycling['from_intersection_id'] ==  int_id)
            | (lts_cycling['to_intersection_id'] ==  int_id)]

nodes_df[nodes_df['node_id'] == int_id].plot(ax = ax)

df.buffer(20).plot(ax = ax, alpha = 0)

df.plot(ax = ax, color = df['colour'])

cx.add_basemap(ax = ax, crs = lts_cycling.crs, source = cx.providers.CartoDB.Positron)

plt.tight_layout()

plt.savefig("intersection_lts2_example.png", dpi = 200)
# -

int_id = 13453244

# +
fig, ax = plt.subplots()

df = lts_cycling[(lts_cycling['from_intersection_id'] ==  int_id)
            | (lts_cycling['to_intersection_id'] ==  int_id)]

nodes_df[nodes_df['node_id'] == int_id].plot(ax = ax, color = 'green')

df.buffer(20).plot(ax = ax, alpha = 0)

df.plot(ax = ax, color = df['colour'])

cx.add_basemap(ax = ax, crs = lts_cycling.crs, source = cx.providers.CartoDB.Positron)

plt.tight_layout()

plt.savefig("intersection_lts1_stop_example.png", dpi = 200)
# -

# ### How many LTS 3+ roads cross LTS 1 or 2 roads with a stop sign?

# There are ~500 segments (0.8% of segments) that end at an all-way stop and are LTS 3 or 4. Currently in the code, these would not have a lowered intersection stress, since our stop sign code only applies to LTS 1 or 2. This is a pretty small fraction, so it's very rare and I think we can ignore it.

print(lts_cycling[(lts_cycling['osm_control_to'] == 'stopall')
            & (lts_cycling['lts'] > 2)][['linear_name_full', 'lts']].shape)

500*100 / lts_cycling.shape[0]

# ## Land use
#
# Daniel merged with edges based on touching: if an edge touched multiple categories, they each got a "1". 

lts_cycling = read_dataframe("data/lts_cycling_2023_centreline_lanes_signals_elevation.geojson")

# downloaded September 30, 2025 from https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP3/1VMJAG
landuse = read_dataframe("../Cycling_data/route_choice/land_use/LandUseShapefiles/DABlockWLandUseV0120220106/DABlockWLandUseV0120220106.shp")

landuse =landuse.to_crs(lts_cycling.crs)

# +
fig, ax = plt.subplots(figsize = (11,9))
landuse.plot(ax = ax, column = 'Class_name', legend = True, legend_kwds={"loc": "upper left"})

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

plt.savefig("landuse.png", dpi = 250)
# -

# create new columns
for c in landuse['Class_name'].unique()[~(landuse['Class_name'].unique() == None)].dropna(): # remove None column
    lts_cycling[c] = 0

# assign to class if overlap is greater than 50% of segment length (with buffer)
overlap_threshold = 0.5

# assign all land uses that intersect with the segment above overlap_threshold
buffer = 10 #metres
for i, row in tqdm(lts_cycling.iterrows()):
    intersect = landuse[landuse.intersects(row['geometry'].buffer(buffer))]
    if len(intersect) > 0:
        # calculate overlap between land use and segment
        fraction = (intersect.intersection(row['geometry'].buffer(buffer)).length 
                    / row['geometry'].buffer(buffer).length)
        intersect['fraction'] = fraction
        intersect = intersect.groupby('Class_name')['fraction'].sum().reset_index() # group classes together
        lts_cycling.loc[i, lts_cycling.columns.isin(
                            intersect[intersect['fraction'] > overlap_threshold]['Class_name'])] = 1


lts_cycling['num_land_use'] = lts_cycling.iloc[:, -10:].sum(axis = 1)

# most things got assigned a land use
print(lts_cycling[lts_cycling['num_land_use'] == 0].shape)

# mostly smaller things that did not get assigned a land use
print(lts_cycling[lts_cycling['num_land_use'] == 0].length.mean())

print(lts_cycling[lts_cycling['num_land_use'] != 0].length.mean())

# some segments end up with more than 1 land use
print(lts_cycling[lts_cycling['num_land_use'] > 1].shape)

# ## Green space

# https://open.toronto.ca/dataset/green-spaces/ "Green Spaces - 4326.geojson" downloaded September 17, 2025
greenspace = read_dataframe("../Cycling_data/route_choice/land_use/Green Spaces - 4326.geojson")

greenspace = greenspace.to_crs(lts_cycling.crs)

# adjust some labels
greenspace.loc[greenspace['AREA_CLASS'] == 'OTHER_CEMETERY', 'AREA_CLASS'] = 'Cemetery'
greenspace.loc[greenspace['AREA_CLASS'] == 'OTHER_HYDRO', 'AREA_CLASS'] = 'Hydro Field/Utility Corridor'
greenspace.loc[greenspace['AREA_CLASS'] == 'OTHER_GOLFCOURSE', 'AREA_CLASS'] = 'Golf Course'

# From description:
#
# PFR Green Spaces are owned and/or operated by the City of Toronto and are derived from PFR's Parkland Asset Repository. They include the area classes: Park, Golf Course, Cemetery, Hydro Field/Utility Corridor, and others. Representation of Green Spaces can change overtime – due to new park acquisitions, development/reconfiguration of land etc. – PFR works to continuously improve the City-PFR-owned portions of this dataset as new information arises.
#
# All other Green Spaces were created by the GCC and include area classes with the prefix of "OTHER_". These green spaces are derived through city-wide parcel analysis.

# By inspection, probably the 'OTHER_XXX' ones can all be called 'Park'

greenspace['class'] = greenspace['AREA_CLASS']
greenspace.loc[greenspace['AREA_CLASS'].str.contains('OTHER'), 'class'] = 'Park'

# +
fig, ax = plt.subplots(figsize = (11,9))
greenspace.plot(ax = ax, column = 'class', legend = True, legend_kwds={"loc": "lower right"}, cmap = 'tab20')

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

plt.savefig("greenspace.png", dpi = 250)
# -

# create new columns
for c in greenspace['class'].unique():
    lts_cycling[c] = 0

# +
# assign all green space types that intersect with the segment
buffer = 50
overlap_threshold = 0.5
count = 0
for i, row in tqdm(lts_cycling.iterrows()):
    intersect = greenspace[greenspace.intersects(row['geometry'].buffer(buffer))]
    if len(intersect) > 0:
        intersect = intersect.explode() # convert multipolygon to a series of polygons if applicable
        fraction = (intersect.intersection(row['geometry'].buffer(buffer)).length 
                    / row['geometry'].buffer(buffer).length)
    
        intersect['fraction'] = fraction
        intersect = intersect.groupby('class')['fraction'].sum().reset_index() # group classes together
        lts_cycling.loc[i, lts_cycling.columns.isin(
                            intersect[intersect['fraction'] > overlap_threshold]['class'])] = 1
    count += 1


# -

lts_cycling['num_greenspace'] = lts_cycling[greenspace['class'].unique()].sum(axis = 1)

# cul de sac has 0. Park is by far the largest
print(lts_cycling[greenspace['class'].unique()].sum(axis = 0))

# none have no intersections. Park is by far the largest
print(lts_cycling[greenspace['class'].unique()].sum(axis = 0))

# This looks more reasonable than just straight touching.

# +
fig, ax = plt.subplots(figsize = (11,9))
greenspace[greenspace['class'] == 'Park'].plot(ax = ax, alpha = 0.5)
landuse[landuse['Class_name'] == 'Parks'].plot(ax = ax, color = 'red', alpha = 0.5)
lts_cycling[lts_cycling['Park'] == 1].plot(ax = ax, color = 'green', linewidth = 1, alpha = 0.7, label = "Intersects with 'Park' green space (blue)")
lts_cycling[lts_cycling['Parks'] == 1].plot(ax = ax, color = 'yellow', linewidth = 1, alpha = 0.7, label = "Intersects with 'Park' land use (red)")

ax.set_xticks([])
ax.set_yticks([])

ax.legend()

plt.tight_layout()

plt.savefig("greenspace_park_intersects.png", dpi = 250)
plt.savefig("greenspace_park_intersects.pdf")
# -

# ## Tree cover
#
# The landcover dataset is extremely finegrained and too large to work with. Filter to just trees to use for calculating shade.

from pyogrio import read_info
# https://open.toronto.ca/dataset/topographic-mapping-treed-area/, downloaded October 31, 2025
print(read_info('../Cycling_data/route_choice/land_use/2018_Tree_Canopy_Study_Geodatabase/LandCover2018.gdb'))

path = "../Cycling_data/route_choice/land_use/2018_Tree_Canopy_Study_Geodatabase"
try:
    landcover = read_dataframe("{}/treecover2018.geojson".format(path))
    #crs of the original geodatabase, forgot to set it for all file sections
    landcover = landcover.set_crs("EPSG:2952", allow_override=True)
except:
    from pyogrio import read_info
    print(read_info('{}/LandCover2018.gdb'.format(path)))

    # this is in geodatabase format, takes a long time to read in
    # loop through features
   
    dfs = [] 
    inc = 50
    count = 0
    
    while count*inc < 1800: # number of features is 1812 in the landcover database
        print(count)
        treecover_gdb = read_dataframe('{}/LandCover2018.gdb'.format(path), columns = ['Desc'], 
                                       skip_features=count*inc, max_features=inc)
        treecover_gdb = treecover_gdb[treecover_gdb['Desc'] == 'tree']
        if len(treecover_gdb) == 0:
            count += 1
            continue

        descs = []
        geoms = []
        for i, row in tqdm(treecover_gdb.iterrows()):
            for geom in row['geometry'].geoms:
                descs.append(row['Desc'])
                geoms.append(geom)
                
        df = gpd.GeoDataFrame(geometry = geoms, crs = treecover_gdb.crs)
        df['Desc'] = descs
        
        df.to_file("{}/treecover2018_{}.geojson".format(path, count))
            
        dfs.append(df)
        count += 1
        
    # last section
    treecover_gdb = read_dataframe('{}/LandCover2018.gdb'.format(path), columns = ['Desc'], skip_features=1800)
    treecover_gdb = treecover_gdb[treecover_gdb['Desc'] == 'tree']
    if len(treecover_gdb) > 0:

        descs = []
        geoms = []
        for i, row in tqdm(treecover_gdb.iterrows()):
            for geom in row['geometry'].geoms:
                descs.append(row['Desc'])
                geoms.append(geom)
                
        df = gpd.GeoDataFrame(geometry = geoms, crs = treecover_gdb.crs)
        df['Desc'] = descs
        
        df.to_file("{}/treecover2018_{}.geojson".format(path,count))
            
        dfs.append(df)
    
        df.to_file("{}/treecover2018_{}.geojson".format(path,count))
    
    landcover = pd.concat(dfs)
    landcover.to_file("{}/treecover2018.geojson".format(path))

landcover = landcover.to_crs(lts_cycling.crs)

lts_cycling['shade'] = np.nan

for i, row in tqdm(lts_cycling[lts_cycling['shade'].isna()].iterrows()):
    intersect = landcover[landcover.intersects(row['geometry'])]
    if len(intersect) == 0:
        lts_cycling.loc[i, ['shade']] = 0
    else:
        shade_fraction = intersect.intersection(row['geometry']).length.sum() / row['geometry'].length
        lts_cycling.loc[i, ['shade']] = shade_fraction

lts_cycling.to_file("data/lts_cycling_2023_centreline_landuse.geojson")

# +
dbfile = open('data/lts_cycling_2023_centreline_landuse.pkl', 'ab')

# source, destination
pickle.dump(lts_cycling, dbfile)                    
dbfile.close()

# +

fig, ax = plt.subplots(figsize = (12,8))

xmin = 6.25e5
xmax = 6.30e5
ymin = 4.840e6
ymax = 4.844e6

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.1)

lts_cycling.cx[xmin:xmax, ymin:ymax].plot(ax = ax, vmin = 0, vmax = 0.8, cax = cax, column = 'shade', legend = True,  legend_kwds={"label": "Shade fraction"
                                                               }, 
                                          linewidth = 2, 
                                         path_effects=[pe.Stroke(linewidth=3, foreground='k'), pe.Normal()])
landcover.cx[xmin:xmax, ymin:ymax].plot(ax = ax,  color = 'green', alpha = 0.7)

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.set_xticks([])
ax.set_yticks([])

cx.add_basemap(ax = ax, crs = lts_cycling.crs, zoom = 15)

plt.tight_layout()

plt.savefig("shade_comparison.png", dpi=300)

# +

fig, ax = plt.subplots(figsize = (12,8))

xmin = 6.23e5
xmax = 6.28e5
ymin = 4.838e6
ymax = 4.842e6

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.1)

lts_cycling.cx[xmin:xmax, ymin:ymax].plot(ax = ax, vmin = 0, vmax = 0.8, cax = cax, column = 'shade', legend = True,  legend_kwds={"label": "Shade fraction"
                                                               }, 
                                          linewidth = 2, 
                                         path_effects=[pe.Stroke(linewidth=3, foreground='k'), pe.Normal()])
landcover.cx[xmin:xmax, ymin:ymax].plot(ax = ax,  color = 'green', alpha = 0.7)

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.set_xticks([])
ax.set_yticks([])

cx.add_basemap(ax = ax, crs = lts_cycling.crs, zoom = 15)

plt.tight_layout()

plt.savefig("shade_comparison2.png", dpi=300)
# -

# ## Street lights

lts_cycling = read_dataframe("data/lts_cycling_2023_centreline_landuse.geojson")

# https://open.toronto.ca/dataset/topographic-mapping-poles/, downloaded October 22, 2025
poles = read_dataframe("../Cycling_data/route_choice/land_use/Poles - 4326.geojson")
poles = poles.to_crs(lts_cycling.crs)

poles['SUBTYPE_DESC'].value_counts()

# What is a Pedestrian Light Pole? vs. a Street Light Pole?
#
# Based on the map below, it looks like pedestrian light poles are in parks and street light poles are on streets. Include both when thinking about lighting.
#
# To make assumptions about lighted area, look at how closely they are spaced together - half the typical distance should be the buffer size.

# +
fig, ax = plt.subplots(figsize = (10,10))

xmin = 6.365e5
xmax = 6.38e5
ymin = 4.8382e6
ymax = 4.840e6

poles[poles['SUBTYPE_DESC'] == 'Street Light Pole'].cx[xmin:xmax, ymin:ymax].plot(ax = ax, color = 'orange')
poles[poles['SUBTYPE_DESC'] == 'Pedestrian Light Pole'].cx[xmin:xmax, ymin:ymax].plot(ax = ax)



ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

cx.add_basemap(ax =ax, crs = lts_cycling.crs, source = cx.providers.CartoDB.Positron)
# -

# Looking at, say, Coleman Ave, there are 12 lights in 335 m, so that's one light every ~30 m.
#
# Buffer each light to 15 m to assume lighted area.
#
# I paced two lights on Coleman and they were 47 paces apart. 

lights = poles[poles['SUBTYPE_DESC'].isin(['Street Light Pole', 'Pedestrian Light Pole', 'Street Light and Traffic Signal Pole'])]

dists = []
count = 0
for i, row in tqdm(lights.iterrows()):
    distances = lights['geometry'].distance(row['geometry']).values
    dists += list(distances[distances < 100])
    count += 1
    if count > 200:
        break

dists = np.array(dists)

plt.hist(dists[dists > 0], bins = 50);

from shapely.ops import unary_union

buffer = 20

# precalculate the buffer, this is slow
lights_buffer = lights.buffer(buffer)

# 21 minutes to run

lts_cycling['light'] = np.nan

# takes ~30 min to run
for i, row in tqdm(lts_cycling[lts_cycling['light'].isna()].iterrows()):
    intersect = lights_buffer[lights_buffer.intersects(row['geometry'])]
    if len(intersect) == 0:
        lts_cycling.loc[i, ['light']] = 0
    else:
        # use unary union so as not to double-count buffer zones
        light_fraction = unary_union(intersect).intersection(row['geometry']).length / row['geometry'].length
        lts_cycling.loc[i, ['light']] = light_fraction

# Final network file for use in next steps

lts_cycling.to_file("data/lts_cycling_2023_centreline_landuse_light.geojson")

# +
fig, ax = plt.subplots(figsize = (10,10))

xmin = 6.36e5
xmax = 6.38e5
ymin = 4.8382e6
ymax = 4.8405e6

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.1)

lts_cycling.cx[xmin:xmax, ymin:ymax].plot(ax = ax, column = 'light', cax = cax, legend=True,
                                         legend_kwds={"label": "Street lighting fraction" },
                                         linewidth = 2, 
                                         path_effects=[pe.Stroke(linewidth=3, foreground='k'), pe.Normal()])

lights.cx[xmin:xmax, ymin:ymax].buffer(buffer).plot(ax = ax, alpha = 0.5)
lights.cx[xmin:xmax, ymin:ymax].plot(ax = ax,  markersize = 10, color = 'k')


ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

cx.add_basemap(ax =ax, crs = utm_crs, source = cx.providers.CartoDB.Positron)

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

plt.savefig("streetlights.png", dpi = 300)

# +
fig, ax = plt.subplots(figsize = (10,10))

xmin = 6.22e5
xmax = 6.27e5
ymin = 4.840e6
ymax = 4.844e6

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.1)

lts_cycling.cx[xmin:xmax, ymin:ymax].plot(ax = ax, column = 'light', cax = cax, legend=True,
                                         legend_kwds={"label": "Street lighting fraction" },
                                         linewidth = 2, 
                                         path_effects=[pe.Stroke(linewidth=3, foreground='k'), pe.Normal()])

lights.cx[xmin:xmax, ymin:ymax].buffer(buffer).plot(ax = ax, alpha = 0.5)
lights.cx[xmin:xmax, ymin:ymax].plot(ax = ax,  markersize = 10, color = 'k')


ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

cx.add_basemap(ax =ax, crs = utm_crs, source = cx.providers.CartoDB.Positron)

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

plt.savefig("streetlights_west.png", dpi = 300)

# +
fig, ax = plt.subplots(figsize = (10,10))

xmin = 6.25e5
xmax = 6.30e5
ymin = 4.838e6
ymax = 4.842e6

divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.1)

lts_cycling.cx[xmin:xmax, ymin:ymax].plot(ax = ax, column = 'light', cax = cax, legend=True,
                                         legend_kwds={"label": "Street lighting fraction" },
                                         linewidth = 2, 
                                         path_effects=[pe.Stroke(linewidth=3, foreground='k'), pe.Normal()])

lights.cx[xmin:xmax, ymin:ymax].buffer(buffer).plot(ax = ax, alpha = 0.5)
lights.cx[xmin:xmax, ymin:ymax].plot(ax = ax,  markersize = 10, color = 'k')


ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

cx.add_basemap(ax =ax, crs = utm_crs, source = cx.providers.CartoDB.Positron)

ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()

plt.savefig("streetlights_west2.png", dpi = 300)
