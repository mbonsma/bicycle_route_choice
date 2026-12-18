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

# # Trip stats

import pandas as pd
import numpy as np
import ast
import geopandas as gpd
from tqdm import tqdm
from matplotlib import pyplot as plt

map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")

data_gdf = gpd.read_file("data/trips_bike_score_filtered.geojson")

trips_bike_filtered = pd.read_csv("data/trips_bike_filtered.csv")
toronto_trips = trips_bike_filtered[(trips_bike_filtered['start_city'] == 'Toronto') 
    & (trips_bike_filtered['end_city'] == 'Toronto')]

toronto_trips = toronto_trips[toronto_trips['section_id'].isin(data_gdf['section_id'])]

# section id is the original section id, not the split section id
user_trip_counts = toronto_trips.groupby('user_uuid')['section_id'].count().reset_index().sort_values(by = 'section_id')

num_users = toronto_trips['user_uuid'].unique().shape[0]
num_trips = toronto_trips.shape[0]
num_single_trip_users = (user_trip_counts['section_id'] == 1).sum()

print("After filtering, there are {} unique users who made {} trips,".format(num_users,
                                                                            num_trips),
     "an average of {} trips per user.".format(round(num_trips/num_users, 1)))

print("{} users ({}% of users) made just one trip.".format(num_single_trip_users, round(num_single_trip_users*100/num_users, 1)))
      

print("The largest number of trips by one user was {}.".format(user_trip_counts['section_id'].max()))

# ### Trip purpose

toronto_trips['edited_manual_purpose'] = toronto_trips['manual_purpose']

print(toronto_trips['edited_manual_purpose'].value_counts())

# group all these into 'home'
toronto_trips.loc[toronto_trips['edited_manual_purpose'].isin(['going_home', 'return_home', 'go_home', 'going_home...',
                                                              'mode_of transportation to get home', 'commute_home']),
    'edited_manual_purpose'] = 'home'

toronto_trips.loc[toronto_trips['edited_manual_purpose'].isin(['commute_to work', 'ride_to work', 'commute',
                                                              'dropoff_child at school and continue up to work', 
                                                              'working']),
    'edited_manual_purpose'] = 'work'

toronto_trips.loc[toronto_trips['edited_manual_purpose'].isin(['posting_pride bbq signs for city event', 'check_in on friends house']),
    'edited_manual_purpose'] = 'personal-business'

toronto_trips.loc[toronto_trips['edited_manual_purpose'] == 'shopping-grocerie', 'edited_manual_purpose'] = 'shopping-groceries'

other_purposes = toronto_trips['edited_manual_purpose'].value_counts().tail(
    len(toronto_trips['edited_manual_purpose'].value_counts()) - 8).index

other_count = toronto_trips[toronto_trips['edited_manual_purpose'].isin(other_purposes)].shape[0]

# ### Trip date and time

toronto_trips['datetime'] = pd.to_datetime(toronto_trips['start_fmt_time_section'], 
               format = 'mixed', dayfirst = False)
              #format = "%Y-%m-%dT%H:%M:%S.%f-04:00")

toronto_trips['end_datetime'] = pd.to_datetime(toronto_trips['end_fmt_time_section'], 
               format = 'mixed', dayfirst = False)

date_by_user = toronto_trips.groupby('user_uuid')['datetime'].agg([max, min]).reset_index()

deltas = (date_by_user['max'] -date_by_user['min']).astype('timedelta64[s]').values.astype('int')

# May 15 civil twilight ends at 5:52 am and begins at 8:36 pm. 
#
# June 20, it begins at 5:35 am and ends at 9:02 pm. 

# +
# trips where at least part of the trip took place between 8 pm and 6 am

night_trips_8pm = toronto_trips[(toronto_trips['datetime'].dt.hour < 6) 
            | (toronto_trips['datetime'].dt.hour >= 20)
            | (toronto_trips['end_datetime'].dt.hour >= 20)
            | (toronto_trips['end_datetime'].dt.hour < 6)].shape[0]

night_trips_9pm = toronto_trips[(toronto_trips['datetime'].dt.hour < 6) 
            | (toronto_trips['datetime'].dt.hour >= 21)
            | (toronto_trips['end_datetime'].dt.hour >= 21)
            | (toronto_trips['end_datetime'].dt.hour < 6)].shape[0]

# -

print("{} trips ({}% of trips) had some or all of the trip between 8 pm and 6 am.".format(night_trips_8pm, 
                                                                        round(night_trips_8pm*100/num_trips, 1)))

print("{} trips ({}% of trips) had some or all of the trip between 9 pm and 6 am.".format(night_trips_9pm, 
                                                                        round(night_trips_9pm*100/num_trips, 1)))

demographics = pd.read_csv("../Cycling_data/THATS/original_data/Demographics/IndDem_October 25.csv")

toronto_demographics = demographics[demographics['THATS AppID'].isin(toronto_trips['user_uuid'])]

print(toronto_demographics['THATS gender'].value_counts())

# Gender is fairly even: 336 gender 1 and 270 gender 2. I don't know which is which. 

# ### Supplementary figure

# +
fig, axs = plt.subplots(2,2, figsize = (8,8))

axs[0,0].hist(user_trip_counts['section_id'], bins = np.arange(0,100,3))

axs[0,0].set_xlabel("Number of trips per user")
axs[0,0].set_ylabel("Number of users")

axs[0,1].hist(toronto_demographics['THATS age'], bins = 20)

axs[0,1].set_ylabel("Number of users")
axs[0,1].set_xlabel("User age")

main_purposes = toronto_trips['edited_manual_purpose'].value_counts().head(8)
xlabels = list(main_purposes.index) + ["other"]

axs[1,0].bar(xlabels, list(main_purposes.values) + [other_count])
axs[1,0].set_xticklabels(xlabels, rotation=40, ha='right')

axs[1,0].set_ylabel("Number of trips")

axs[1,0].set_xlabel("Trip purpose")


axs[1,1].hist(toronto_trips['datetime'].dt.date, bins = 20)



xticks = axs[1,1].get_xticks()
xticklabels = axs[1,1].get_xticklabels()

axs[1,1].set_xticks(xticks)
axs[1,1].set_xticklabels(xticklabels, rotation=40, ha='right')

axs[1,1].set_label("Trip date")
axs[1,1].set_ylabel("Number of trips")

axs[0,0].set_title("A", loc = 'left', fontsize = 16)
axs[0,1].set_title("B", loc = 'left', fontsize = 16)
axs[1,0].set_title("C", loc = 'left', fontsize = 16)
axs[1,1].set_title("D", loc = 'left', fontsize = 16)

plt.tight_layout()

plt.savefig("trip_purposes_dates_ages.png", dpi = 200)
plt.savefig("trip_purposes_dates_ages.pdf")
# -

# ## Trip metrics

trip_metrics_matched = pd.read_csv("data/trip_metrics_matched_routes.csv")
trip_metrics_shortest = pd.read_csv("data/trip_metrics_shortest_paths.csv")
turn_summary_matched = pd.read_csv("data/matched_trip_turn_summary.csv")

trip_metrics = trip_metrics_matched.merge(trip_metrics_shortest, on = 'section_id', suffixes = ("_matched", "_shortest"))

trip_metrics = trip_metrics[trip_metrics['section_id'].isin(data_gdf['section_id2'])]

trip_metrics = trip_metrics.merge(turn_summary_matched, on = 'section_id', how = 'left')

# ### Variable correlations

trip_metrics['total_turns'] = trip_metrics['left_turns'] + trip_metrics['right_turns']

import seaborn as sns
sns.set_theme(style="white")

# variables to calculate correlation
correlation_cols = ['path_length_m_matched', 'trail_length_m_matched',
       'cycle_track_length_m_matched', 'bike_lane_length_m_matched',
                    'longest_lowstress_component_w_int_m_matched',
                    'longest_infra_component_matched',
                    'avg_vehicle_speed_matched', 'local_road_len_matched',
       'collector_len_matched', 'arterial_len_matched',
       'wrong_way_length_m_matched', 'grade_0_2_matched', 'grade_2_5_matched',
       'grade_5_10_matched', 'grade_over_10_matched', 'grade_neg_0_2_matched',
       'grade_neg_2_5_matched', 'grade_neg_5_10_matched',
       'grade_over_neg_10_matched', 'greenspace_matched',
       'neighbourhood_matched', 'mixeduse_matched', 'employment_matched',
       'shaded_len_matched', 'lighted_len_matched',
       'lts1_matched', 'lts2_matched', 'lts3_matched', 'lts4_matched',
       'lts_weighted_length_matched', 'left_turns', 'right_turns', 'total_turns', 'stress_straight', 'left_nosignal', 
                   'left_control']

for col in correlation_cols:
    trip_metrics[col + "_frac"] = trip_metrics[col] / trip_metrics['path_length_m_matched']

correlation_cols_frac = []
for col in correlation_cols:
    correlation_cols_frac.append(col + "_frac")

frac = False
if frac == True:
    sub_df = trip_metrics[['path_length_m_matched', # not scaled
         'trail_length_m_matched_frac',
         'cycle_track_length_m_matched_frac',
         'bike_lane_length_m_matched_frac',
         'longest_lowstress_component_w_int_m_matched_frac',
         'longest_infra_component_matched_frac',
         'avg_vehicle_speed_matched', # not scaled
         'local_road_len_matched_frac',
         'collector_len_matched_frac',
         'arterial_len_matched_frac',
         'wrong_way_length_m_matched_frac',
         'grade_0_2_matched_frac',
         'grade_2_5_matched_frac',
         'grade_5_10_matched_frac',
         'grade_over_10_matched_frac',
         'grade_neg_0_2_matched_frac',
         'grade_neg_2_5_matched_frac',
         'grade_neg_5_10_matched_frac',
         'grade_over_neg_10_matched_frac',
         'greenspace_matched_frac',
         'neighbourhood_matched_frac',
         'mixeduse_matched_frac',
         'employment_matched_frac',
         'shaded_len_matched_frac',
         'lighted_len_matched_frac',
         'lts1_matched_frac',
         'lts2_matched_frac',
         'lts3_matched_frac',
         'lts4_matched_frac',
         'lts_weighted_length_matched', # not scaled
         'left_turns_frac',
         'right_turns_frac',
         'total_turns_frac',
         'stress_straight_frac',
         'left_nosignal_frac',
         'left_control_frac']]
else:
    sub_df = trip_metrics[correlation_cols]

# rename columns
if frac == True:
    sub_df.columns = ['Total length', 'Trail fraction',
           'Cycle track fraction', 'Bike lane fraction',
            'Longest low stress component fraction', # including intersections
            'Longest infrastructure component fraction', # cycle track or path
            'Avg vehicle speed', 'Local road fraction',
           'Collector fraction', 'Arterial fraction',
           'Wrong way fraction', 'Grade 0-2%', 'Grade 2-5%',
           'Grade 5-10%', 'Grade >10%', 'Grade 0 to -2%',
           'Grade -2% to -5%', 'Grade -5% to -10%',
           'Grade <-10%', 'Greenspace fraction',
           'Neighbourhood fraction', 'Mixed use fraction', 'Employment fraction',
           'Shaded fraction', 'Lighted fraction',
           'lts1', 'lts2', 'lts3', 'lts4',
           'LTS-weighted length', 'Left turns per km', 
            'Right turns per km', 'Total turns per km', 
            'High stress straight per km', 
            'Unsignalized left per km', 
            'Signalized left per km']
else:
    sub_df.columns = ['Total length', 'Trail length',
           'Cycle track length', 'Bike lane length',
            'Longest low stress component length', # including intersections
            'Longest infrastructure component length', # cycle track or path
            'Avg vehicle speed', 'Local road length',
           'Collector length', 'Arterial length',
           'Wrong way length', 'Grade 0-2%', 'Grade 2-5%',
           'Grade 5-10%', 'Grade >10%', 'Grade 0 to -2%',
           'Grade -2% to -5%', 'Grade -5% to -10%',
           'Grade <-10%', 'Greenspace length',
           'Neighbourhood length', 'Mixed use length', 'Employment length',
           'Shaded length', 'Lighted length',
           'lts1', 'lts2', 'lts3', 'lts4',
           'LTS-weighted length', 'Left turns', 
            'Right turns', 'Total turns', 
            'High stress straight', 
            'Unsignalized left', 
            'Signalized left']

# ### Supplementary figure

# +
# Compute the correlation matrix
corr = sub_df.corr()

# Generate a mask for the upper triangle
mask = np.triu(np.ones_like(corr, dtype=bool))

# Set up the matplotlib figure
f, ax = plt.subplots(figsize=(11, 9))

# Generate a custom diverging colormap
cmap = sns.diverging_palette(230, 20, as_cmap=True)

if frac == True:
    vmax = 0.6
else:
    vmax = 1
# Draw the heatmap with the mask and correct aspect ratio
sns.heatmap(corr, mask=mask, cmap=cmap, vmax=vmax, center=0,
            square=True, linewidths=.5, cbar_kws={"shrink": .5})

plt.tight_layout()

plt.savefig("matched_trip_variable_correlations_frac_{}.png".format(frac), dpi = 300)
plt.savefig("matched_trip_variable_correlations_frac_{}.pdf".format(frac))
# -

# ## Single-variable plots

# LTS - matched vs shortest path

# +
fig, axs = plt.subplots(2,2, figsize = (9,7.2))

axs[0,0].scatter(map_match_stats['shortest_path_length']/1000, map_match_stats['matched_path_length']/1000, alpha = 0.2)
axs[0,0].set_ylabel("Observed route length (km)")
axs[0,0].set_xlabel("Shortest route length (km)")
axs[0,0].plot([0,800], [0,800], color = 'k', linestyle = '--', label = r'$y=x$')


axs[0,0].set_xscale('log')
axs[0,0].set_yscale('log')

axs[0,0].set_xlim(0.1, 8*10**1)
axs[0,0].set_ylim(0.1, 8*10**1)
axs[0,0].legend()


axs[0,1].scatter(map_match_stats['shortest_path_length_lts_weighted']/1000, map_match_stats['matched_path_length_lts_weighted']/1000, alpha = 0.2)
axs[0,1].set_ylabel("LTS-weighted length of observed route (km)")
axs[0,1].set_xlabel("LTS-weighted length of shortest route (km)")
axs[0,1].plot([0,800], [0,800], color = 'k', linestyle = '--', label = r'$y=x$')

axs[0,1].set_xscale('log')
axs[0,1].set_yscale('log')

axs[0,1].set_xlim(0.1, 8*10**1)
axs[0,1].set_ylim(0.1, 8*10**1)
axs[0,1].legend()

bin_width = 0.1
axs[1,0].hist(trip_metrics['lts_weighted_length_shortest'] / trip_metrics['path_length_m_shortest'], alpha = 0.5, 
        bins = np.arange(1-bin_width/2, 4 + bin_width, bin_width), label = 'Shortest routes')
axs[1,0].hist(trip_metrics['lts_weighted_length_matched'] / trip_metrics['path_length_m_matched'], alpha =0.5,
        bins = np.arange(1-bin_width/2, 4 + bin_width, bin_width), label = 'Observed routes')


axs[1,0].axvline(1, linestyle = "--", color = 'green', alpha = 0.8, label = "All LTS 1")

axs[1,0].axvline(2, linestyle = "--", color = 'blue', alpha = 0.8, label = "Mostly LTS 2")

axs[1,0].axvline(3, linestyle = "--", color = 'goldenrod', alpha = 0.8, label = "Mostly LTS 3")

axs[1,0].axvline(4, linestyle = "--", color = 'red', alpha = 0.8, label = "All LTS 4")

axs[1,0].legend()

axs[1,0].set_xlabel("LTS-weighted length divided by route length")
axs[1,0].set_ylabel("Number of trips")

axs[1,1].hist(round((map_match_stats['matched_path_length'] - map_match_stats['shortest_path_length'])/map_match_stats['matched_path_length'],5), 
            bins = np.arange(-1-bin_width/2, 1+bin_width/2, bin_width), alpha = 0.5, color = 'green',
           label = "Route length")

axs[1,1].hist(round((map_match_stats['matched_path_length_lts_weighted']- map_match_stats['shortest_path_length_lts_weighted'])/map_match_stats['matched_path_length_lts_weighted'],5), 
            bins = np.arange(-1-bin_width/2, 1+bin_width/2, bin_width), alpha = 0.5, color = 'purple',
            label = "Lts-weighted\nroute length")



axs[1,1].axvline(np.median((map_match_stats['matched_path_length']- map_match_stats['shortest_path_length'])/map_match_stats['matched_path_length']), color = 'green',
              linestyle = ":", label = 'Median')

axs[1,1].axvline(np.median((map_match_stats['matched_path_length_lts_weighted']
                       - map_match_stats['shortest_path_length_lts_weighted'])/map_match_stats['matched_path_length_lts_weighted']), color = 'purple',
              linestyle = ":")


axs[1,1].set_xlim(-1,1)

axs[1,1].set_ylabel("Number of trips")
axs[1,1].set_xlabel("Fractional difference between\nobserved and shortest route")

axs[1,1].legend()

plt.tight_layout()

plt.savefig("lts_routes_comparison.png", dpi = 300)
plt.savefig("lts_routes_comparison.pdf")
# -

# Wrong-way travel is slightly less common for matched paths than shortest paths.

# +
fig, ax = plt.subplots(figsize = (5,4))
ax.hist(trip_metrics['wrong_way_length_m_shortest'] / trip_metrics['path_length_m_shortest'], alpha = 0.5, 
       label = "Shortest", bins = np.arange(0, 0.35, 0.02))
ax.hist(trip_metrics['wrong_way_length_m_matched'] / trip_metrics['path_length_m_matched'],  alpha = 0.5,
       label = "Matched", bins = np.arange(0, 0.35, 0.02));

ax.legend()

ax.set_xlabel("Fraction of route on wrong-way roads")
ax.set_ylabel("Number of trips")

plt.tight_layout()
plt.savefig("wrong_way_travel_fraction.png", dpi = 200)

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['shaded_len_shortest'], alpha = 0.5, bins = np.arange(0, 10, 0.5))
ax.hist(trip_metrics['shaded_len_matched'] , alpha = 0.5, bins = np.arange(0, 10, 0.5));
# -

# Median shortest path has 3.5% shade cover, median matched path has 4.1% shade cover. 

print((trip_metrics['shaded_len_shortest'] / trip_metrics['path_length_m_shortest'] ).median())

print((trip_metrics['shaded_len_matched'] / trip_metrics['path_length_m_matched'] ).median())

# Matched paths are a bit shadier than shortest paths. 

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['shaded_len_shortest'] / trip_metrics['path_length_m_shortest'], alpha = 0.5, bins = np.arange(0,0.8, 0.02), label = 'shortest')
ax.hist(trip_metrics['shaded_len_matched'] / trip_metrics['path_length_m_matched'], alpha = 0.5, bins = np.arange(0,0.8, 0.02), label = 'matched');

ax.legend()
#ax.set_yscale('log')
ax.set_xlim(0, 0.4)

ax.set_xlabel("Fraction of route that is shaded")
ax.set_ylabel("Number of trips")
# -

# Matched paths have more uphill climbs than shortest paths. But is this just because they're longer?

# +
fig, ax = plt.subplots()

ax.scatter(trip_metrics['uphill_elev_sum_shortest'] / trip_metrics['path_length_m_shortest'], trip_metrics['uphill_elev_sum_matched'] / trip_metrics['path_length_m_matched'],
          alpha = 0.5)
ax.set_xscale('log')
ax.set_yscale('log')

ax.plot([0.00001, 10**4], [0.00001, 10**4], color = 'k', linestyle = '--')

ax.set_xlim(1*10**-5, 1*10**0)
ax.set_ylim(1*10**-5, 1*10**0)

ax.set_title("Uphill elevation change per m")

ax.set_xlabel("Shortest path")
ax.set_ylabel("Matched path")
# -

print(np.median(trip_metrics['uphill_elev_sum_shortest'] / trip_metrics['path_length_m_shortest']))

print(np.median(trip_metrics['uphill_elev_sum_matched'] / trip_metrics['path_length_m_matched']))

# The effect decreases when we normalize by length.
#
# About half of trips have a longer uphill climb on the matched than shortest path. 
# After normalizing by length, 35% of matched paths have more uphill per km than shortest paths

trip_metrics[(trip_metrics['uphill_elev_sum_matched'] / trip_metrics['path_length_m_matched']) 
                > (trip_metrics['uphill_elev_sum_shortest'] / trip_metrics['path_length_m_shortest'])].shape

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['abs_elev_sum_shortest'], alpha = 0.5, bins = np.arange(0, 300, 5), label = 'shortest')
ax.hist(trip_metrics['abs_elev_sum_matched'], alpha = 0.5 , bins = np.arange(0, 300, 5),  label = 'matched');

ax.legend()
#ax.set_yscale('log')
#ax.set_xlim(0, 0.4)

ax.set_xlabel("Absolute cumulative elevation change (m)")
ax.set_ylabel("Number of trips")

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['uphill_elev_sum_shortest'], alpha = 0.5, bins = np.arange(0, 300, 5), label = 'shortest')
ax.hist(trip_metrics['uphill_elev_sum_matched'], alpha = 0.5 , bins = np.arange(0, 300, 5),  label = 'matched');

ax.legend()
#ax.set_yscale('log')
#ax.set_xlim(0, 0.4)

ax.set_xlabel("Cumulative uphill elevation (m)")
ax.set_ylabel("Number of trips")
# -

for col in ['lts1_shortest', 'lts2_shortest', 'lts3_shortest', 'lts4_shortest']:
    trip_metrics[col + "_frac"] = trip_metrics[col] / trip_metrics['path_length_m_shortest']

trip_metrics['low_stress_matched_frac'] = trip_metrics['lts1_matched_frac'] + trip_metrics['lts2_matched_frac']
trip_metrics['low_stress_shortest_frac'] = trip_metrics['lts1_shortest_frac'] + trip_metrics['lts2_shortest_frac']

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.hist(trip_metrics['low_stress_shortest_frac'], bins = np.arange(0,1.05, 0.05), alpha = 0.5,
       label = "Shortest")
ax.hist(trip_metrics['low_stress_matched_frac'],  bins = np.arange(0,1.05, 0.05), alpha = 0.5,
       label = "Matched")

ax.set_xlabel("Fraction of route that is low-stress")
ax.set_ylabel("Number of trips")

ax.legend()

plt.tight_layout()

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['shaded_len_shortest'] / trip_metrics['path_length_m_shortest'], alpha = 0.5, bins = np.arange(0,0.8, 0.02), label = 'shortest')
ax.hist(trip_metrics['shaded_len_matched'] / trip_metrics['path_length_m_matched'], alpha = 0.5, bins = np.arange(0,0.8, 0.02), label = 'matched');

ax.legend()
#ax.set_yscale('log')
ax.set_xlim(0, 0.4)

ax.set_xlabel("Fraction of route that is shaded")
ax.set_ylabel("Number of trips")
# -

trip_metrics['local_no_infra_len_matched'] = trip_metrics['local_road_len_matched'] - trip_metrics['local_w_infra_len_matched']
trip_metrics['collector_no_infra_len_matched'] = trip_metrics['collector_len_matched'] - trip_metrics['collector_w_lane_len_matched'] - trip_metrics['collector_w_track_len_matched']
trip_metrics['arterial_no_infra_len_matched'] = trip_metrics['arterial_len_matched'] - trip_metrics['arterial_w_lane_len_matched'] - trip_metrics['arterial_w_track_len_matched']

trip_metrics['not_trail_length_m_matched'] = trip_metrics['path_length_m_matched'] - trip_metrics['trail_length_m_matched']
trip_metrics['not_trail_length_m_shortest'] = trip_metrics['path_length_m_shortest'] - trip_metrics['trail_length_m_shortest']

trip_metrics['trail_length_m_matched'].mean()

trip_metrics['trail_length_m_shortest'].mean()

(trip_metrics['trail_length_m_matched'] / trip_metrics['path_length_m_matched']).mean()

(trip_metrics['trail_length_m_shortest'] / trip_metrics['path_length_m_shortest']).mean()

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['trail_length_m_shortest'] / trip_metrics['path_length_m_shortest'], 
        alpha = 0.5, bins = np.arange(0,0.8, 0.02), label = 'shortest')
ax.hist(trip_metrics['trail_length_m_matched'] / trip_metrics['path_length_m_matched'], 
        alpha = 0.5, bins = np.arange(0,0.8, 0.02), label = 'matched');

ax.legend()
#ax.set_yscale('log')
ax.set_xlim(0, 0.4)

ax.set_xlabel("Fraction of route on trail")
ax.set_ylabel("Number of trips")

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['arterial_len_shortest'] / trip_metrics['path_length_m_shortest'], 
        alpha = 0.5, bins = np.arange(0,1, 0.05), label = 'shortest')
ax.hist(trip_metrics['arterial_len_matched'] / trip_metrics['path_length_m_matched'], 
        alpha = 0.5, bins = np.arange(0,1, 0.05), label = 'matched');

ax.legend()
#ax.set_yscale('log')
#ax.set_xlim(0, 0.4)

ax.set_xlabel("Fraction of route on arterial")
ax.set_ylabel("Number of trips")
# -

(trip_metrics['arterial_len_matched'] / trip_metrics['path_length_m_matched']).mean()

(trip_metrics['arterial_len_shortest'] / trip_metrics['path_length_m_shortest']).mean()

# +
fig, ax = plt.subplots()

ax.hist(trip_metrics['cycle_track_length_m_shortest'] / trip_metrics['path_length_m_shortest'], 
        alpha = 0.5, bins = np.arange(0,1, 0.05), label = 'shortest')
ax.hist(trip_metrics['cycle_track_length_m_matched'] / trip_metrics['path_length_m_matched'], 
        alpha = 0.5, bins = np.arange(0,1, 0.05), label = 'matched');

ax.legend()
#ax.set_yscale('log')
#ax.set_xlim(0, 0.4)

ax.set_xlabel("Fraction of route on cycle tracks")
ax.set_ylabel("Number of trips")
# -

(trip_metrics['cycle_track_length_m_shortest'] / trip_metrics['path_length_m_shortest']).mean()

(trip_metrics['cycle_track_length_m_matched'] / trip_metrics['path_length_m_matched']).mean()

total_road_lengths = trip_metrics[[ 'local_no_infra_len_matched', 'local_w_infra_len_matched',
             'collector_no_infra_len_matched', 'collector_w_lane_len_matched', 'collector_w_track_len_matched',
             'arterial_no_infra_len_matched', 'arterial_w_lane_len_matched', 'arterial_w_track_len_matched', 'trail_length_m_matched']].sum(axis = 0) / 1000

xlabels = ['Local road without infra', 'Local road with infra',
           'Collector without infra', 'Collector with bike lane','Collector with cycle track',
           'Arterial without infra', 'Arterial with bike lane','Arterial with cycle track',
           'Trail']

# +
fig, ax = plt.subplots()

ax.bar(total_road_lengths.index, total_road_lengths)

ax.set_xticklabels(xlabels, rotation = 30, ha = 'right');

ax.set_ylabel("Total km in matched trips")

plt.tight_layout()

plt.savefig("matched_trip_infrastructure_breakdown.png", dpi = 300)
# -

total_lts = trip_metrics[['lts1_matched', 'lts2_matched', 'lts3_matched', 'lts4_matched']].sum(axis = 0) / 1000

# +
fig, ax = plt.subplots()

ax.bar(total_lts.index, total_lts)

ax.set_xticklabels(['LTS 1', 'LTS 2', 'LTS 3', 'LTS 4'], rotation = 30, ha = 'right');

ax.set_ylabel("Total km in matched trips")

plt.tight_layout()

plt.savefig("matched_trip_lts_breakdown.png", dpi = 300)
# -

# ### Plot matched trips on map - weight segment by number of trips using it
#
# - create gdf of matched routes with count of segments

matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

nodes_df = gpd.read_file("data/lts_cycling_2023_nodes.geojson")

# +
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

from functions import simplify_network

lts_simple = simplify_network(lts)

lts['observed_count'] = 0

for i, row in tqdm(matched_routes_df.iterrows()):
    route = ast.literal_eval(row['route'])
    # add 1 for each observation
    lts.loc[lts['centreline_id'].isin(route),'observed_count'] += 1

# +
fig, ax = plt.subplots()

lts.plot(ax = ax, linewidth = np.log(lts['observed_count'] + 1))
# -

# ## Turn and intersection statistics

from functions import get_start_and_end_nodes, edges_to_nodes

turns_df = pd.read_csv("data/matched_trip_turn_statistics.csv")
turns_df_shortest = pd.read_csv("data/shortest_path_turn_statistics.csv")

all_turns = turns_df['turn_angle']

# Based on this, the dip is at about 60 degrees - this would be a good cutoff

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.hist(all_turns, bins = 90);

ax.axvline(60, color = 'k')
ax.axvline(90, color = 'k', linestyle = "--", label = "90 degrees")


ax.fill_between((0, 60), 10**5, color = 'grey', alpha = 0.5, label = 'Assume no turn')
#ax.fill_between((120, 180), 10**5, color = 'grey', alpha = 0.5)


ax.set_ylim(10**0, 10**5)
ax.set_xlim(0,180)

ax.set_ylabel("Number of segments")

ax.set_xlabel("Angle between consecutive route segments")

ax.legend()

ax.set_yscale('log')

plt.tight_layout()

plt.savefig("matched_routes_turn_angles.png", dpi = 250)
# -

# Now plot separately for left vs right turns

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.hist(turns_df[turns_df['cross_product'] < 0]['turn_angle'], alpha = 0.5, bins = np.arange(0,180, 3), label = 'Right turns');
ax.hist(turns_df[turns_df['cross_product'] > 0]['turn_angle'], alpha = 0.5, bins = np.arange(0,180, 3), label = 'Left turns');

#ax.axvline(60, color = 'k')
ax.axvline(90, color = 'k', linestyle = "--", label = "90 degrees")


ax.fill_between((0, 60), 10**5, color = 'grey', alpha = 0.5, label = 'Assume no turn')
#ax.fill_between((120, 180), 10**5, color = 'grey', alpha = 0.5)


ax.set_ylim(0, 4000)
ax.set_xlim(0,180)

ax.set_ylabel("Number of segments")

ax.set_xlabel("Angle between consecutive route segments")

ax.legend()

#ax.set_yscale('log')

plt.tight_layout()

plt.savefig("matched_routes_turn_angles_by_direction.png", dpi = 250)
# -

# What to calculate / compare between matched and shortest trips:
# - turns / left turns / right turns per km (per trip is unfair since shortest trips are shorter on average)
# - two types of potentially high-stress intersections: compare prevalence between observed and shortest path

from functions import summarize_turns

turns_summary = summarize_turns(turns_df)

turns_summary_shortest = summarize_turns(turns_df_shortest)

turns_summary = turns_summary.merge(trip_metrics[['section_id','path_length_m_matched', 'path_length_m_shortest']], on = 'section_id')

turns_summary = turns_summary.merge(turns_summary_shortest, on = 'section_id', suffixes = ("_matched", "_shortest"))

# +
fig, ax = plt.subplots()

ax.hist(turns_summary['left_turns_shortest'] / turns_summary['path_length_m_shortest'], alpha = 0.5, bins = np.arange(0, 0.01, 0.0005), label = 'shortest')
ax.hist(turns_summary['left_turns_matched'] / turns_summary['path_length_m_matched'], alpha = 0.5, bins = np.arange(0, 0.01, 0.0005), label = 'matched');

ax.legend()

ax.set_xlabel("Left turns per km")
ax.set_ylabel("Number of trips")
# -

# More turns in the matched paths, both left and right.

# +
fig, ax = plt.subplots()

ax.hist(turns_summary['right_turns_shortest'] / turns_summary['path_length_m_shortest'], alpha = 0.5, bins = np.arange(0, 0.01, 0.0005), label = 'shortest')
ax.hist(turns_summary['right_turns_matched'] / turns_summary['path_length_m_matched'], alpha = 0.5, bins = np.arange(0, 0.01, 0.0005), label = 'matched');

ax.legend()

ax.set_xlabel("Right turns per km")
ax.set_ylabel("Number of trips")
# -

np.mean(turns_summary['stress_straight_shortest'] / turns_summary['path_length_m_shortest'])

np.mean(turns_summary['stress_straight_matched'] / turns_summary['path_length_m_matched'])

# This is interesting: matched routes have more turns than shortest paths overall, and slightly fewer stressful "straight" movements. 

# Matched routes have more signalized left turns than shortest paths. 

np.mean(turns_summary['left_signal_matched'] / turns_summary['path_length_m_matched'])

np.mean(turns_summary['left_signal_shortest'] / turns_summary['path_length_m_shortest'])

# +
fig, ax = plt.subplots()

ax.hist(turns_summary['stress_straight_shortest'] / turns_summary['path_length_m_shortest'], alpha = 0.5, bins = np.arange(0, 0.006, 0.0002), label = 'shortest')
ax.hist(turns_summary['stress_straight_matched'] / turns_summary['path_length_m_matched'], alpha = 0.5, bins = np.arange(0, 0.006, 0.0002), label = 'matched');

ax.legend()

ax.set_xlabel("High-stress straight movements turns per km")
ax.set_ylabel("Number of trips")
# -

# High stress left turns are almost exactly equal.

np.mean(turns_summary['left_nosignal_shortest'] / turns_summary['path_length_m_shortest'])

np.mean(turns_summary['left_nosignal_matched'] / turns_summary['path_length_m_matched'])

# +
fig, ax = plt.subplots()

ax.hist(turns_summary['left_nosignal_shortest'] / turns_summary['path_length_m_shortest'], alpha = 0.5, bins = np.arange(0, 0.003, 0.0002), label = 'shortest')
ax.hist(turns_summary['left_nosignal_matched'] / turns_summary['path_length_m_matched'], alpha = 0.5, bins = np.arange(0, 0.003, 0.0002), label = 'matched');

ax.legend()

ax.set_xlabel("High-stress left turns per km")
ax.set_ylabel("Number of trips")

ax.set_yscale('log')
# -

# There are ever so slightly more right turns than left turns: 8959 right turns vs 8727 left turns. 

turns_df['turn_dir'].value_counts()

# We shouldn't see many left or right turns when there are only 2 segments at a node. 

# can't be a turn with only 1 edge
assert turns_df[(turns_df['turn_dir'].isin(['left', 'right'])) 
                & (turns_df['num_intersecting_edges'] == 1)].shape[0] == 0

# for left and right turns, some have just 2 edges
turns_df[(turns_df['turn_dir'].isin(['left', 'right']))]['num_intersecting_edges'].value_counts()

((turns_df[(turns_df['turn_dir'].isin(['left', 'right']))]['num_intersecting_edges'] <= 2).sum() / 
 (turns_df[(turns_df['turn_dir'].isin(['left', 'right']))]['num_intersecting_edges'] > 2).sum())

# fraction of junctions that are not turns
print(round((np.array(all_turns) <= 60).sum()*100 / len(all_turns), 1), "% of segment junctions are travelling straight")
