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

# # Filter GPS errors in bike trips
#
# This script is split into part 1 and part 2 with track_gps_errors.py in the middle. 

import geopandas as gpd
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import contextily as cx
from shapely.geometry import LineString, Point
import os
from tqdm import tqdm

# outputs of THATS_expanded_data.py
traces_bike = pd.read_csv("data/traces_bike_unfiltered.csv")
trips_bike = pd.read_csv("data/bike_trips_unfiltered.csv")

assert np.all(np.sort(trips_bike['section_id'].unique()) == np.sort(traces_bike['section_id'].unique()))

traces_bike_gdf = gpd.GeoDataFrame(traces_bike, geometry=gpd.points_from_xy(traces_bike['longitude'], 
                                                                        traces_bike['latitude']),
                             crs="EPSG:4326")

traces_bike_gdf.drop(columns = 'ts').to_file("data/traces_bike_gdf.geojson")

# ### Filtering
#
# - [x] remove trips with start and end points less than 300 m apart
# - [x] remove trips with < 5 GPS traces
# - [x] remove recreational trips
# - [x] remove other GPS errors:
#  - too many imputed traces in a row (three or more traces with identical speed)
#  - two or more consecutive speeds over 12 m/s
#  - trips with any single segment speed over 18 m/s

# filter to toronto only
trips_bike = trips_bike[(trips_bike['start_city'] == 'Toronto') & (trips_bike['end_city'] == 'Toronto')]

trips_bike.shape

# ### Remove short trips
#
# Trips with start and end points less than 300 m apart

# +
start_points = gpd.GeoDataFrame(trips_bike, geometry=gpd.points_from_xy(trips_bike['start_loc_lon_section'], 
                                                                        trips_bike['start_loc_lat_section']),
                               crs="EPSG:4326")

end_points = gpd.GeoDataFrame(trips_bike, geometry=gpd.points_from_xy(trips_bike['end_loc_lon_section'], 
                                                                        trips_bike['end_loc_lat_section']),
                             crs="EPSG:4326")
# -

utm_crs = start_points.estimate_utm_crs()

start_points = start_points.to_crs(utm_crs)
end_points = end_points.to_crs(utm_crs)

trip_displacements = start_points.distance(end_points)

fig, ax = plt.subplots(figsize = (5,3.5))
ax.hist(trip_displacements, bins = np.arange(0, 20000, 100));
ax.axvline(300, color = 'k', label = "Cutoff")
ax.set_yscale('log')
ax.set_ylabel("Number of bike trips")
ax.set_xlabel("Trip displacement (m)")
ax.legend()
plt.tight_layout()
plt.savefig("bike_trip_displacements.png", dpi = 300)

print(trip_displacements[trip_displacements < 300].shape)

trips_bike['displacement'] = trip_displacements

trips_bike_filtered = trips_bike[trip_displacements > 300]

print(trips_bike_filtered.shape)

# ### Remove recreational trips

print(trips_bike_filtered['manual_purpose'].value_counts().head(20).reset_index())

# ### Aside: rough measurement of detour ratio by trip purpose
#
# Estimate displacement with just the successive distances between gps points. This will not be as good as the map-matched result.

traces_bike_gdf = traces_bike_gdf.to_crs(utm_crs)

displacements = []
section_ids = []
for section_id, group in tqdm(traces_bike_gdf.groupby('section_id')):
    displacement = 0
    group = group.sort_values(by = 'fmt_time')
    count = 1
    for i, row in group.iloc[1:].iterrows():
        displacement += row['geometry'].distance(group.iloc[count-1]['geometry'])
        count += 1
    displacements.append(displacement)
    section_ids.append(section_id)

df = pd.DataFrame()
df['section_id'] = section_ids
df['trip_length'] = displacements

trips_bike_filtered = trips_bike_filtered.merge(df, on = 'section_id', how = 'left')
trips_bike_filtered['detour_ratio'] = trips_bike_filtered['trip_length'] / trips_bike_filtered['displacement']

print("Of {} trips, {} ({}%) had no manual trip purpose label.".format(trips_bike_filtered.shape[0], trips_bike_filtered['manual_purpose'].isna().sum(),
                                                                        round(trips_bike_filtered['manual_purpose'].isna().sum()/ trips_bike_filtered.shape[0], 2)*100))

print("Median detour ratio for trips with non-recreation label:", 
      trips_bike_filtered[(trips_bike_filtered['manual_purpose'] != 'excercice-recreation')
         & ~(trips_bike_filtered['manual_purpose'].isna())]['detour_ratio'].median())

print("Median detour ratio for trips with recreation label:", 
      trips_bike_filtered[(trips_bike_filtered['manual_purpose'] == 'excercice-recreation')]['detour_ratio'].median())

# Using raw GPS points (before map-matching), the median detour ratio for trips with a manual label that was not recreational was 1.19, while the median detour ratio for trips labeled recreational was 1.23. This is the crow-fly detour ratio, so not the actual shortest path detour ratio.

# +
fig, axs = plt.subplots(1,2,figsize = (7,4))

axs[0].boxplot(trips_bike_filtered[(trips_bike_filtered['manual_purpose'] != 'excercice-recreation')
                                & ~(trips_bike_filtered['manual_purpose'].isna())]['detour_ratio'])

axs[1].boxplot(trips_bike_filtered[(trips_bike_filtered['manual_purpose'] == 'excercice-recreation')]['detour_ratio'])

for ax in axs:
    ax.set_ylim(0.9,40)
    ax.set_yscale('log')

axs[0].set_title("Manually labeled not recreational")
axs[1].set_title("Manually labeled recreational")

plt.tight_layout()
# -

# remove recreational trips
trips_bike_filtered = trips_bike_filtered[trips_bike_filtered['manual_purpose'] != 'excercice-recreation']

traces_bike_gdf = traces_bike_gdf[traces_bike_gdf['section_id'].isin(trips_bike_filtered['section_id'])]

assert np.all(np.sort(trips_bike_filtered['section_id'].unique()) == np.sort(traces_bike_gdf['section_id'].unique()))

print(trips_bike_filtered.shape)

# ### Filter GPS errors 
#
# Remove other GPS errors:
#  - [x] too many imputed traces in a row (three or more traces with identical speed)
#  - [x] three or more consecutive speeds over 12 m/s
#  - [x] trips with any single segment speed over 18 m/s

# 3 trip sections have no trace
trips_bike_filtered = trips_bike_filtered[trips_bike_filtered['section_id'].isin(traces_bike_gdf['section_id'])]

print(traces_bike_gdf['section_id'].unique().shape[0])

assert traces_bike_gdf['section_id'].unique().shape[0] ==  trips_bike_filtered.shape[0] 

# Filter too-high single speeds

# + editable=true slideshow={"slide_type": ""}
fig, ax = plt.subplots(figsize = (6,4))
    
ax.hist(traces_bike_gdf['speed']*3.6, bins = np.arange(0,75,1));
ax.set_yscale('log')
ax.axvline(18*3.6, linestyle = '--', color = 'k')

ax.set_xlabel("Instantaneous speed (km/h)")
ax.set_ylabel("Number of trajectory points")
plt.tight_layout()
plt.savefig("recorded_speeds.png", dpi = 200)
plt.savefig("recorded_speeds.pdf")
# -

high_speeds = []
for section, group in tqdm(traces_bike_gdf.groupby('section_id')):
    if np.any(group['speed'] > 18):
        high_speeds.append(section)

print(len(high_speeds))

traces_bike_gdf = traces_bike_gdf[~traces_bike_gdf['section_id'].isin(high_speeds)]
trips_bike_filtered = trips_bike_filtered[~trips_bike_filtered['section_id'].isin(high_speeds)]

print(trips_bike_filtered.shape)

# remove trips with less than 5 GPS points
too_few_points = []
for section, group in tqdm(traces_bike_gdf.groupby('section_id')):
    if len(group) < 5:
        too_few_points.append(section)

traces_bike_gdf = traces_bike_gdf[~traces_bike_gdf['section_id'].isin(too_few_points)]
trips_bike_filtered = trips_bike_filtered[~trips_bike_filtered['section_id'].isin(too_few_points)]

print(trips_bike_filtered.shape)


# Detect traces with 3 or more consecutive same headings or speeds

# There are less than a hundred traces with 3 identical consecutive speeds/headings, but when including rounding errors that number jumps dramatically. 
# Questions:
# - what should the rounding cutoff be? Plot distribution of differences and look for natural place, also try sensitivity testing of rounding threshold
# - are there sections where the errors are at the beginning or end of the section and it could be trimmed to salvage some? Would need to adjust trip metrics as well.

# Remove traces with 3 or more consecutive speeds over 12 m/s (43.2 km/h)

def remove_high_speeds(traces_bike_gdf, num_consecutive=3):
    # use np.isclose for speeds and headings because of examples found with same speeds but slight numerical differences
    # consecutive flag code from: https://stackoverflow.com/a/45888072
    # set rtol very small to use atol only
    # examples of headings not tripping the detection that should - use less sensitive threshold for heading than speed

    gps_errors = []
    gps_error_sections = []
    all_sections = []
    
    # for tracking
    speed_error_count = 0
    heading_error_count = 0
    high_speed_count = 0
    speed_diffs = []
    heading_diffs = []
    
    for section, group in tqdm(traces_bike_gdf.groupby('section_id')):
        group = group.sort_values(by = 'fmt_time') # ensure sorted by time
        high_speed = (group['speed'] <= 12).cumsum() # check for 3 or more consecutive speeds over 12 m/s

        df = pd.DataFrame()

        df['high_speed_flag'] = list(high_speed.map(high_speed.value_counts()) >= num_consecutive+1) # +1 here because it counts 1 extra
        df['section_id'] = section
        all_sections.append(df)
        if np.any(df['high_speed_flag'] == True):
            error_types = np.any(df[['high_speed_flag']] == True, axis = 0)
            high_speed_count += error_types['high_speed_flag']
            gps_errors.append(df)
            gps_error_sections.append(section)

    return gps_error_sections, gps_errors, all_sections


high_speed_sections, gps_errors, all_sections = remove_high_speeds(traces_bike_gdf)

traces_bike_gdf = traces_bike_gdf[~traces_bike_gdf['section_id'].isin(high_speed_sections)]
trips_bike_filtered = trips_bike_filtered[~trips_bike_filtered['section_id'].isin(high_speed_sections)]

print(trips_bike_filtered.shape)

# save to file for error investigation step
traces_bike_gdf.drop(columns = 'geometry').to_csv("data/traces_bike_filtered_1.csv", index = None)
traces_bike_gdf.to_file("data/traces_bike_filtered_1.geojson")
trips_bike_filtered.to_csv("data/trips_bike_filtered_1.csv", index = None)

# NEXT: track_gps_erros.py
