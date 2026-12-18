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

# # Measure GPS errors and get stats

import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm
import geopandas as gpd

traces_bike_gdf = pd.read_csv("data/traces_bike_filtered_1.csv")
trips_bike_filtered = pd.read_csv("data/trips_bike_filtered_1.csv")


def detect_gps_errors(traces_bike_gdf, num_consecutive=3, atol=1e-4, rtol=1e-15):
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
        speed = pd.Series(~np.isclose(group.shift(-1)['speed'], group['speed'], atol=atol, rtol=rtol)).cumsum() # consecutive identical speeds
        heading = pd.Series(~np.isclose(group.shift(-1)['heading'], group['heading'], atol=atol*10, rtol=rtol)).cumsum() # consecutive identical headings
        high_speed = (group['speed'] <= 12).cumsum() # check for 3 or more consecutive speeds over 12 m/s
    
        # to get distribution of differences and look for cutoff
        speed_diffs += list(group.shift(-1)['speed'])
        heading_diffs += list(group.shift(-1)['heading'])
    
        df = pd.DataFrame()
        
        df['speed_flag'] = list(speed.map(speed.value_counts()) >= num_consecutive) # use list to reset index to align indices
        df['heading_flag'] = list(heading.map(heading.value_counts()) >= num_consecutive)
        df['high_speed_flag'] = list(high_speed.map(high_speed.value_counts()) >= num_consecutive+1) # +1 here because it counts 1 extra
        df['section_id'] = section
        all_sections.append(df)
        if np.any(df[['speed_flag', 'heading_flag', 'high_speed_flag']] == True):
            error_types = np.any(df[['speed_flag', 'heading_flag', 'high_speed_flag']] == True, axis = 0)
            speed_error_count += error_types['speed_flag']
            heading_error_count += error_types['heading_flag']
            high_speed_count += error_types['high_speed_flag']
            gps_errors.append(df)
            gps_error_sections.append(section)

    return gps_error_sections, gps_errors, all_sections


# #### Check tolerance cutoff

atols = [3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6, 1e-7]
num_removed = []
for i, atol in enumerate(atols):
    gps_error_sections, gps_errors, all_sections = detect_gps_errors(traces_bike_gdf, atol=atol)
    num_removed.append(len(gps_error_sections))


# +
fig, ax = plt.subplots(figsize = (5,4))

ax.plot(atols, num_removed, marker = 'o')
ax.set_xscale('log')
ax.set_xlabel("Absolute tolerance threshold for equality")
ax.set_ylabel("Number of trajectories\nflagged with GPS errors")
ax.axvline(1e-4, linestyle = '--', color = 'k', label = "Chosen threshold")
ax.legend()
plt.tight_layout()
plt.savefig("speed_heading_tolerance_test.png", dpi = 300)
# -

# #### Check distribution of consecutive errors

from functions import count_gps_errors

all_sections_counts = count_gps_errors(traces_bike_gdf)

flags = pd.concat(all_sections_counts)

# Check the distribution of how many speeds and headings in a row are typically glitchy. 

# +
# because the count is mapped to the same length as the dataframe, divide the value count by the value to get the number of consecutive sequences
# of that length
# e.g.: if the speed flag is 5, there will be 5 5s in a row, so divide the count by 5 to get 1 count of 5 in a row
consecutive_speed_counts = (flags['speed_flag'].value_counts() / flags['speed_flag'].value_counts().index).reset_index()
consecutive_heading_counts = (flags['heading_flag'].value_counts() / flags['heading_flag'].value_counts().index).reset_index()

consecutive_speed_counts.columns = ['num_consecutive', 'count']
consecutive_heading_counts.columns = ['num_consecutive', 'count']

# +
fig, axs = plt.subplots(1,2, figsize = (9,3.5))

axs[0].bar(consecutive_speed_counts.sort_values(by = 'num_consecutive')['num_consecutive'], 
       consecutive_speed_counts.sort_values(by = 'num_consecutive')['count'])

axs[0].set_ylim(0, 1700)
axs[0].set_xlim(0, 50)
axs[0].axvline(3, linestyle = '--', color = 'k')

axs[0].set_xlabel("Length of consecutive identical speed sequence")
axs[0].set_ylabel("Number of sequences of length x")
axs[0].set_title("Distribution of consecutive same speeds")


axs[1].bar(consecutive_heading_counts.sort_values(by = 'num_consecutive')['num_consecutive'], 
       consecutive_heading_counts.sort_values(by = 'num_consecutive')['count'])

axs[1].set_ylim(0, 1700)
axs[1].set_xlim(0, 50)
axs[1].axvline(3, linestyle = '--', color = 'k')

axs[1].set_xlabel("Length of consecutive identical heading sequence")
axs[1].set_ylabel("Number of sequences of length x")
axs[1].set_title("Distribution of consecutive same headings")

plt.tight_layout()

plt.savefig("consecutive_same_speeds_headings.png", dpi = 300)
# -

# 3 or more consecutive is the cutoff Daniel used, the logic being this is probably a genuine GPS error. Yes, but possibly we could still successfully snap some of these trajectories to the map?
#
# Why does it peak again at 9 in a row? No one knows, must be something to do with the app and a typical glitch length or something like that.

# +
# cumulative version of the consecutive speed count
fig, ax = plt.subplots()

ax.plot(consecutive_speed_counts.sort_values(by = 'num_consecutive')['num_consecutive'], 
        consecutive_speed_counts.sort_values(by = 'num_consecutive')['count'].cumsum())
ax.set_xlim(0,50)
# -

# After changing the heading absolute tolerance to 10x the speed tolerance, the number of speed and heading errors matches nearly exactly, which is good - the assumption is that these errors should be happening at the same time. 
#
# Some of the errors might be at the beginning or end and could be trimmed possibly. Could look for instances of combined speed and heading errors to verify.
#
# - [x] Check sections with speed errors but not heading errors - what do they look like?
# - [x] How much / how many can we save by trimming?

# +
concurrent_error_sections = []
non_concurrent_error_sections = []

for section, group in tqdm(flags.groupby('section_id')):
    concurrent_errors = group[(group['speed_flag'] > 2) & (group['heading_flag'] > 2)]
    non_concurrent_errors = group[((group['speed_flag'] > 2) & (group['heading_flag'] == 1))
                                  | ((group['speed_flag'] == 1) & (group['heading_flag'] > 2)) ]

    if len(concurrent_errors) != 0:
        concurrent_error_sections.append(group)
    if len(non_concurrent_errors) > 1:
        non_concurrent_error_sections.append(group)
# -

# In every case I've looked at so far, the non-matching speed and heading errors are cases where the heading is flagged for one extra trace than the speed, so actually these are fine. Detect these by changing the non-concurrent flag to > 1 length.

# ### Get stats for GPS errors
#
# - number of consecutive points
# - error sections per trip
# - length of trip
# - displacement of trip
# - displacement of error sections
#
# Make a dataframe where each error fragment has stats:
# - number of consecutive points in error fragment
# - section ID
# - distance covered in error section
# - section length
# - section displacement
# - section number of points

utm_crs = "EPSG:32617"

# make geodataframe for measuring lengths
flags_gdf =  gpd.GeoDataFrame(
    flags, geometry=gpd.points_from_xy(flags.longitude, flags.latitude), crs="EPSG:4326"
)
flags_gdf = flags_gdf.to_crs(utm_crs)

section_ids = []
num_consecutive = []
error_displacements = []
error_times = []
total_section_lengths = []
total_section_times = []
assertionerrors = []
total_section_points = []
for section, group in tqdm(flags_gdf.groupby('section_id')):
    # these are the problem areas
    trim_inds = group[(group['speed_flag'] >= 2)].index # use just speed for simplicity
    
    if len(trim_inds) > 1: # there is a flagged problem
        start_inds = [trim_inds[0]] + list(trim_inds[1:][np.diff(trim_inds) > 1]) # left indices of problem areas
        end_inds = list(trim_inds[:-1][np.diff(trim_inds) > 1]) + [trim_inds[-1]] # right indices of problem areas
        
        gap_start_inds = [group.index[0]] + list(trim_inds[:-1][np.diff(trim_inds) > 1]) + [trim_inds[-1]] # left indices of gaps
        gap_end_inds = [trim_inds[0]] + list(trim_inds[1:][np.diff(trim_inds) > 1]) + [group.index[-1]] # right indices of gaps


        total_section_displacement = group.iloc[0]['geometry'].distance(group.iloc[-1]['geometry'])
        total_section_time = group.iloc[-1]['ts'] - group.iloc[0]['ts']
        
        # loop through sections
        for i, start_ind in enumerate(start_inds):
            end_ind = end_inds[i]
            #error_section = traces_bike_gdf[traces_bike_gdf['section_id'] == section].sort_values(by = 
            #                                            'fmt_time')[start_ind:end_ind]
            error_section = group[start_ind:end_ind+1]
            try:
                assert error_section['speed_flag'].unique()[0] == len(error_section)
            except:
                assertionerrors.append(section)
            error_displacement = error_section.iloc[0]['geometry'].distance(error_section.iloc[-1]['geometry'])
            error_displacements.append(error_displacement)
            error_times.append(error_section.iloc[-1]['ts'] - error_section.iloc[0]['ts'])
            section_ids.append(section)
            num_consecutive.append(len(error_section)) # number of consecutive points
            total_section_lengths.append(total_section_displacement)
            total_section_times.append(total_section_time)
            total_section_points.append(len(group))
            

error_df = pd.DataFrame()
error_df['section_id'] = section_ids
error_df['total_section_displacement'] = total_section_lengths
error_df['total_section_time'] = total_section_times
error_df['total_section_points'] = total_section_points
error_df['gps_error_points'] = num_consecutive
error_df['gps_error_displacement'] = error_displacements
error_df['gps_error_time'] = error_times

error_df.to_csv("data/gps_error_stats.csv", index = None)

# NEXT: filter_trips_2.ipynb
