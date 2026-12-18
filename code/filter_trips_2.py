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

# # Filter GPS errors part 2

import geopandas as gpd
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import contextily as cx
from shapely.geometry import LineString, Point
import os
from tqdm import tqdm

# +
# these are the trips with any gps errors
# from track_gps_errors.ipynb
gps_error_stats = pd.read_csv("data/gps_error_stats.csv")

traces_bike_gdf = gpd.read_file("data/traces_bike_filtered_1.geojson")
trips_bike_filtered = pd.read_csv("data/trips_bike_filtered_1.csv")
# -

# ### Filter based on consecutive GPS errors
#
# First stage:
# - [x] remove entire trips if there are < 5 points without gps errors in the entire trip. (Not checking consecutive at this point)
# - [x] when keeping error sections: error section displacement should be < some max length (i.e. 300 m of error) to allow map matching. Based on the average displacement per error section, 300 metres corresponds with 3-4 points typically, so make the cutoff 300 m.
#
# Loop through sections in error stats:
# - determine if it will be split at that error point
# - determine if any can potentially be saved, go to next section
#
# Second stage:
# - [x] remove entire trips if longest error-free section is < 300 m displacement
# - [x] remove entire trips if there are < 5 consecutive points without gps errors in the entire trip
# - [x] split trips at error sections above length cutoff
# - [x] keep split sections if >= 5 points and > 300 m displacement

error_length_cutoff = 300 # metres
sections = []
needs_split = [] # fill with true or false
keep_trip = [] # fill with true or false
for section, group in gps_error_stats.groupby('section_id'):
    sections.append(section)
    needs_split.append( np.any(group['gps_error_displacement'] > error_length_cutoff)) # check if any error sections exceed the cutoff length
    keep_trip.append((group['total_section_points'].unique() - group['gps_error_points'].sum())[0] >= 5)

print(len(sections)) # this is the number of sections with any gps errors

split_sections = np.array(sections)[np.array(needs_split)]
keep_sections = np.array(sections)[np.array(keep_trip)]

# the ones not in gps error stats df
error_free_sections = list(trips_bike_filtered[~trips_bike_filtered['section_id'].isin(gps_error_stats['section_id'])]['section_id'])

print(len(error_free_sections))

assert len(gps_error_stats['section_id'].unique()) + len(error_free_sections) == len(trips_bike_filtered)

# What is the relationship between number of error points and the length of the error section?

# +
fig, ax = plt.subplots()

ax.scatter(gps_error_stats['gps_error_points'], gps_error_stats['gps_error_displacement'], alpha = 0.3)

# 12 m/s is 12*30 metres in 30 seconds
ax.plot([0,200], [0, 200*12*30], 'k--', label = "sustained speed cutoff")

ax.set_xlabel("Number of consecutive error points")
ax.set_ylabel("Distance traveled during error section")

ax.set_xlim(0,200)
ax.set_ylim(0,16000)

# -

# The upper bound line would be set by the max speed filtering probably?

# On average for all the gps error sections we are talking 78 metres per error point, so ~4 error points in 300 metres ish. 

print(gps_error_stats['gps_error_displacement'].mean() / gps_error_stats['gps_error_points'].mean())

# #### Trim sections with errors
#
# - loop through sections with errors
# - [x] remove entire trips if longest error-free section is < 300 m displacement
# - [x] remove entire trips if there are < 5 consecutive points without gps errors in the entire trip
# - [x] split trips at error sections above length cutoff
# - [x] keep split sections if >= 5 points and > 300 m displacement

# We can also keep all sections with no errors and keep the ones that are long enough

from functions import count_gps_errors

all_sections_counts = count_gps_errors(traces_bike_gdf)

flags = pd.concat(all_sections_counts)

utm_crs = 'EPSG:32617'
# make geodataframe for measuring lengths
flags_gdf =  gpd.GeoDataFrame(
    flags, geometry=gpd.points_from_xy(flags.longitude, flags.latitude), crs="EPSG:4326"
)
flags_gdf = flags_gdf.to_crs(utm_crs)

# +
original_lengths_all = []
trimmed_lengths_all = []
trimmed_trajectories_all = []
section_dict = {}

for section, group in tqdm(flags_gdf.groupby('section_id')):
    if section not in sections:  # this is a list of all the sections with some kind of gps error
        continue # don't need to do any splitting or removal
    if section not in keep_sections: # some of the sections identified for split will be discarded anyway, skip those
        continue

    # remaining sections have GPS errors that might be salvageable

    section_dict[section] = []
    
    # detect the problem areas
    trim_inds = group[(group['speed_flag'] >= 2)].index
    if len(trim_inds) < 2: 
        print("Trajectory included with no errors") # this shouldn't happen for this iteration since the filtering for <2 has already been done
        continue # 2 or less GPS errors, ignore

    error_stats = gps_error_stats[gps_error_stats['section_id'] == section]

    start_inds = [int(trim_inds[0])] + list(trim_inds[1:][np.diff(trim_inds) > 1]) # left indices of problem areas
    end_inds = list(trim_inds[:-1][np.diff(trim_inds) > 1]) + [int(trim_inds[-1])] # right indices of problem areas

    # filter based on error section length - if length is below cutoff, keep it in the trace
    start_inds = list(np.array(start_inds)[error_stats['gps_error_displacement'] > error_length_cutoff])
    end_inds = list(np.array(end_inds)[error_stats['gps_error_displacement'] > error_length_cutoff])

    # first section between start and first GPS error, middle sections, end section after last GPS error
    gap_start_inds = [int(group.index[0])] + end_inds # left indices of gaps
    gap_end_inds = start_inds + [int(group.index[-1] + 1)] # right indices of gaps
    
    for i, start_ind in enumerate(gap_start_inds):
        end_ind = gap_end_inds[i]
        trimmed_trajectory = traces_bike_gdf[traces_bike_gdf['section_id'] == section].sort_values(by = 
                                                    'fmt_time')[start_ind:end_ind]

        if len(trimmed_trajectory) < 5: # less than 5 gps points in trimmed section, discard
            section_dict[section].append("less than 5 points")
            continue 
            
        # also get trip displacement here and filter
        trimmed_trajectory = trimmed_trajectory.to_crs(utm_crs)

        trimmed_displacement = trimmed_trajectory.iloc[0]['geometry'].distance(trimmed_trajectory.iloc[-1]['geometry'])
        if trimmed_displacement < 300: # less than 300m displacement in trimmed section, discard
            section_dict[section].append("less than 300 m")
            continue
        
        original_lengths_all.append(len(group))
        trimmed_lengths_all.append(len(trimmed_trajectory))
        trimmed_trajectory['section_id2'] = section + str(i)
        trimmed_trajectories_all.append(trimmed_trajectory)

# -

trimmed_trajectories_df = pd.concat(trimmed_trajectories_all)

assert len(gps_error_stats['section_id'].unique()) + len(error_free_sections) == len(trips_bike_filtered)
assert len(trips_bike_filtered) == len(flags.groupby('section_id'))

print(len(trips_bike_filtered))

trimmed_section_counts = trimmed_trajectories_df.groupby('section_id')['section_id2'].unique().reset_index()['section_id2'].apply(len)
trimmed_section_lengths = trimmed_trajectories_df.groupby('section_id')['section_id'].apply(len)
original_section_lengths = flags_gdf[flags_gdf['section_id'].isin(trimmed_trajectories_df['section_id'])].groupby('section_id')['section_id'].apply(len)

# +
df = pd.DataFrame()

df['section_id'] = trimmed_trajectories_df['section_id'].unique()
df['trimmed_section_length'] = trimmed_section_lengths.values
df['original_section_length'] = original_section_lengths.values
df['trimmed_section_count'] = trimmed_section_counts
# -

assert np.all(df['original_section_length'] >= df['trimmed_section_length'])
assert np.all(df[df['trimmed_section_length'] == df['original_section_length']]['trimmed_section_count'] == 1)

# - how many don't actually need to be split after all
# - how many passed the >5 points test but don't have > 5 consecutive points after split
# - how many were trimmed into one trajectory
# - how many were trimmed into multiple trajectories

# +
print("Of {} trip sections, {} have no sections with > 2 consecutive GPS errors, leaving {} with some errors.".format(len(trips_bike_filtered), 
                                                                                                    len(error_free_sections), len(sections)))

print("Of {} trip sections with some GPS errors, {} have < 5 points with no errors and are fully removed.".format(len(sections), 
                                                                                                                  len(sections) - np.sum(np.array(keep_trip))))

kept_second_round = flags_gdf[flags_gdf['section_id'].isin(trimmed_trajectories_df['section_id'])]['section_id'].unique()
print("Of {} remaining trip sections with some GPS errors, ".format(np.sum(np.array(keep_trip)))
      +"{} had at least one error-free section with >=5 consecutive points and >= 300m.".format(len(kept_second_round)))

print("Of {} sections, {} were split at GPS errors into multiple traces, ".format(len(kept_second_round), np.sum(df['trimmed_section_count'] > 1))
      + "{} were trimmed shorter to remove error sections, and ".format(np.sum((df['trimmed_section_length'] < df['original_section_length']) 
                                                                               & (df['trimmed_section_count'] == 1)))
     + "{} were not split or trimmed at all (error sections were all < 300m).".format(np.sum(df['trimmed_section_length'] == df['original_section_length'])))

print("In total, {} had no errors, and {} sections with errors were saved, ".format(len(error_free_sections), len(kept_second_round)) 
      + "for {} total trips split into {} sections.".format(len(error_free_sections) + len(kept_second_round),
                                                                   len(error_free_sections) + len(trimmed_trajectories_df['section_id2'].unique())))
# -

# More filtering will be done after choice set generation: trips with less than some cutoff number of reasonable alternatives should be removed.

# 3356 sections just in Toronto.

trips_bike_filtered2 = trips_bike_filtered[(trips_bike_filtered['section_id'].isin(error_free_sections))
                    | (trips_bike_filtered['section_id'].isin(trimmed_trajectories_df['section_id']))]

# ### Save data

# +
# note that some of these have been split and the metadata in trips would need to be changed
trips_bike_filtered2.to_csv("data/trips_bike_filtered.csv", index = None)

traces_bike_gdf[traces_bike_gdf['section_id'].isin(error_free_sections)].drop(columns = 'geometry').to_csv("data/traces_bike_filtered_no_errors.csv", index = None)
trimmed_trajectories_df.drop(columns = 'geometry').to_csv("data/traces_bike_filtered_trimmed.csv", index = None)
# -

# NEXT: map_matching.py

# ## Extras

# #### Stats and checks

assert len(kept_second_round) == len(trimmed_trajectories_df['section_id'].unique())

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.hist(df['trimmed_section_count'], bins = np.arange(0.5,5.5, 1))
ax.set_yscale('log')
ax.set_xticks([1,2,3,4])

ax.set_ylabel("Number of trip sections")
ax.set_xlabel("Number of resulting trimmed sections")

plt.tight_layout()

plt.savefig("Number_of_trim_sections.png", dpi = 250)

# +
fig, ax = plt.subplots(figsize = (10,10))

section =  '648263b4af1e340bf0555309'

flags_gdf[flags_gdf['section_id'] == section].plot(ax = ax, alpha = 0.5, label = 'Original trajectory')
trimmed_trajectories_df[ trimmed_trajectories_df['section_id'] == section].plot(ax = ax, alpha = 0.5, label = 'Saved sections')

cx.add_basemap(ax = ax, zoom = 14, crs = utm_crs, source=cx.providers.CartoDB.Voyager)

ax.set_xticks([])
ax.set_yticks([])

ax.set_title(section)

plt.tight_layout()

plt.savefig("trimmed_trip_{}.png".format(section), dpi = 300)

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.scatter(original_lengths_all, trimmed_lengths_all, alpha = 0.3)
ax.plot([0,1000], [0,1000], color = 'k', linestyle = '--')
ax.set_ylim(0,450)
ax.set_xlim(0, 1000)
ax.set_xlabel("Original number of traces in section")
ax.set_ylabel("Trimmed number of traces in section")
ax.set_title("Keeping all sections")

plt.tight_layout()
