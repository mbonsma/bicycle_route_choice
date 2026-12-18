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

# + [markdown] id="_4dI6CNLfQ_F"
# # This program pivots the trip metrics data into a format suitable for biogeme

# + id="T2wtCpEgf5ZR"
import pandas as pd
import math
import numpy as np
import argparse
# -

parser = argparse.ArgumentParser()
parser.add_argument('--n', type=int, help='number of alternatives in the choice set')
parser.add_argument('--k', type=int, help='max size of choice set')
parser.add_argument('--detour', type=float, help='detour ratio to filter')
args = parser.parse_args()

# run experiment
num_alternatives = args.n
k = args.k
detour_threshold = args.detour

overall_method = "doubly_stochastic"
#overall_method = "deterministic"
filter_overlapping = False
similarity_threshold = 1
fraction = False # whether to convert variables to fraction
filter_high_detour = True

if filter_overlapping == True:
    if k == 60:
        fn = "data/trip_metrics_{}_alternatives_{}_filtered_{}_{}_percent.csv".format(num_alternatives, 
                                                            overall_method, filter_overlapping,
                                                            int(similarity_threshold*100))
    else:
        fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}_{}_percent.csv".format(num_alternatives, 
                                                            overall_method, k, filter_overlapping,
                                                            int(similarity_threshold*100))
else:
    if k == 60:
        fn = "data/trip_metrics_{}_alternatives_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, filter_overlapping)
    else:
        fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, filter_overlapping)
    

df = pd.read_csv(fn)

if k == 60:
    choice_sets = pd.read_csv("{}_path_nodes_w_observed.csv".format(overall_method))
else:
    choice_sets = pd.read_csv("{}_path_nodes_w_observed_k_{}.csv".format(overall_method, k))

choice_sets.shape

# subset choice set to match trip metrics
choice_sets = df[['section_id', 'path_id']].merge(choice_sets, on = ['section_id', 'path_id'], how = 'left')

df.shape

df.columns

df[df['path_id'] == df['path_id'].max()][['local_road_len', 'collector_len', 'arterial_len',
       'arterial_w_lane_len', 'arterial_w_track_len', 'collector_w_lane_len',
       'collector_w_track_len', 'local_w_infra_len']].mean()

# Given the distribution of values here, perhaps it would be better to bin these differently so that the spread is more balanced?

df[df['path_id'] == df['path_id'].max()][['grade_0_2',
       'grade_2_5', 'grade_5_10', 'grade_over_10', 'grade_neg_0_2',
       'grade_neg_2_5', 'grade_neg_5_10', 'grade_over_neg_10']].mean()

df[['grade_0_2',
       'grade_2_5', 'grade_5_10', 'grade_over_10', 'grade_neg_0_2',
       'grade_neg_2_5', 'grade_neg_5_10',  'grade_over_neg_10']].mean()

# define new grade bins
df['grade_over_neg_5'] = df[['grade_neg_5_10', 'grade_over_neg_10']].sum(axis = 1)
df['grade_over_5'] = df[['grade_5_10', 'grade_over_10']].sum(axis = 1)

choice_sets.shape

# make sure all paths are present 
assert choice_sets['path_nodes'].isna().sum() == 0

assert len(df[np.any(df.isna(), axis = 1)]) == 0

shape_orig = df[df['path_id'] == df['path_id'].max()].shape[0]

# Filter by trip length - keep only > 1000

remove_short_trips = False

if remove_short_trips == True:
    keep_sections = df[df['path_id'] == num_alternatives -1][df[df['path_id'] == num_alternatives -1]['path_length_m'] >= 1000]['section_id']
    df = df[df['section_id'].isin(keep_sections)]

# Filter by detour ratio

if filter_high_detour == True:
    map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")
    map_match_stats['detour_ratio'] = map_match_stats['matched_path_length'] / map_match_stats['shortest_path_length']
    keep_sections = map_match_stats[map_match_stats['detour_ratio'] < detour_threshold]['section_id2']
    df = df[df['section_id'].isin(keep_sections)]

keep_sections.shape

map_match_stats['detour_ratio']

df = df.sort_values(by = ['section_id', 'path_id'])

np.quantile(map_match_stats['detour_ratio'],0.5)

np.quantile(map_match_stats['detour_ratio'],0.9)

# this is how many high-detour trips are removed
print("{} of {} high-detour trips are removed".format(shape_orig - df[df['path_id'] == df['path_id'].max()].shape[0],
                                                     shape_orig))

# These categories basically add up to the total length

# +
# change to km units

df['path_length_km'] = df['path_length_m'] / 1000
# -

# check: the total distance and the distance in each LTS category should sum
assert np.all(np.abs(df['path_length_m'] - df[['lts1', 'lts2', 'lts3', 'lts4']].sum(axis = 1 )) < 0.00001)

from matplotlib import pyplot as plt
plt.hist(df['path_length_m']/1000, bins = np.arange(0,25, 1));

# group lanes and tracks for collector due to low kms
df['collector_w_infra_len'] = df['collector_w_track_len'] + df['collector_w_lane_len']

df.columns

# Convert to km units for easier interpretation of parameters

for col in ['trail_length_m', 'cycle_track_length_m', 'bike_lane_length_m',
            'longest_lowstress_component_m', 'longest_lowstress_component_w_int_m',
       'longest_infra_component',
       'right_way_length_m', 'wrong_way_length_m', 'grade_0_2', 'grade_2_5',
       'grade_5_10', 'grade_over_5', 'grade_over_10', 'grade_neg_0_2', 'grade_neg_2_5', 'grade_neg_5_10', 'grade_over_neg_5',
       'grade_over_neg_10', 'greenspace', 'neighbourhood', 'mixeduse',
       'employment', 'shaded_len', 'lighted_len', 'local_road_len', 
         'collector_len',  'arterial_len', 
            'arterial_w_lane_len', 'arterial_w_track_len', 'collector_w_lane_len',
       'collector_w_track_len', 'collector_w_infra_len', 'local_w_infra_len',
            'lts1', 'lts2', 'lts3', 'lts4', 'lts_weighted_length']:
    df[col] = df[col]/1000 

df['total_turns'] = df['left_turns'] + df['right_turns']
#df['total_signal'] = df['left_signal'] + df['right_signal']

# +
# rename to km

df = df.rename(columns = {'trail_length_m':'trail_length_km', 'cycle_track_length_m':'cycle_track_length_km', 
                     'bike_lane_length_m':'bike_lane_length_km',
       'right_way_length_m':'right_way_length_km', 'wrong_way_length_m':'wrong_way_length_km', 
        'longest_lowstress_component_m':'longest_lowstress_component_km',
                          'longest_lowstress_component_w_int_m':'longest_lowstress_component_w_int_km'})
# -

# check: the total distance and the distance in each LTS category should sum
assert np.all(np.abs(df['path_length_km'] - df[['lts1', 'lts2', 'lts3', 'lts4']].sum(axis = 1 )) < 0.00001)

(df['path_length_km'] - ( df['local_road_len'] + df['trail_length_km'] + df['collector_len'] +
                         df['arterial_len'])).max()

df['arterial_no_infra'] = df['arterial_len'] - (df['arterial_w_track_len'] + df['arterial_w_lane_len'])
# sometimes for rounding reasons a small negative number pops out - set to 0
df.loc[df['arterial_no_infra'] < 0, 'arterial_no_infra'] = 0

df['collector_no_infra'] = df['collector_len'] - (df['collector_w_track_len'] + df['collector_w_lane_len'])
df.loc[df['collector_no_infra'] < 0, 'collector_no_infra'] = 0

df['local_no_infra'] = df['local_road_len'] - df['local_w_infra_len']

df.columns

# +
# create fraction categories
# the grade categories are also in distance: should these be absolute or relative?

for col in ['trail_length_km', 'cycle_track_length_km', 'bike_lane_length_km',
            'longest_lowstress_component_km',
       'longest_lowstress_component_w_int_km', 'longest_infra_component',
       'right_way_length_km', 'wrong_way_length_km', 'grade_0_2',
       'grade_2_5', 'grade_5_10', 'grade_over_10', 'grade_neg_0_2',
       'grade_neg_2_5', 'grade_neg_5_10', 'grade_over_neg_10', 'greenspace',
       'neighbourhood', 'mixeduse', 'employment', 'shaded_len', 'lighted_len',
       'local_road_len', 'collector_len', 'arterial_len',
       'arterial_w_lane_len', 'arterial_w_track_len', 'arterial_no_infra', 'collector_w_lane_len',
       'collector_w_track_len', 'collector_no_infra', 'local_w_infra_len',  'local_no_infra', 'lts1', 'lts2',
       'lts3', 'lts4', 'lts_weighted_length', 'left_turns', 'right_turns',
       'stress_straight', 'left_nosignal', 'left_control', 'total_turns', 'grade_over_neg_5', 'grade_over_5', 'path_length_km',
       'collector_w_infra_len']:

    df["{}_frac".format(col)] = df[col] / df['path_length_km']
# -

df.iloc[:,df.columns.str.contains('frac')].max()

# We aren't using every alternative computed in the choice set. Create a mapping between path ids and a reindexed ID removing gaps.

np.sort(df['path_id'].unique())

# original path ID : new path ID (1-indexed for biogeme)
path_id_mapping = dict(zip(np.sort(df['path_id'].unique()), range(1,len(df['path_id'].unique()) + 1) ))

df['new_path_id'] = df['path_id'].map(path_id_mapping)

# assign an availability to get used in biogeme
df['availability'] = 1

# Remove trips with only 1 member

choice_set_sizes = df['section_id'].value_counts().reset_index()

remove_sections = choice_set_sizes[choice_set_sizes['count'] < 2]['section_id']

len(remove_sections)

df = df[~df['section_id'].isin(remove_sections)]

df.columns

# track + lane should be less than or equal to the full length
assert np.isclose((df['arterial_len'] - (df['arterial_w_track_len'] + df['arterial_w_lane_len'])).min(),0)
assert np.isclose((df['collector_len'] - (df['collector_w_track_len'] + df['collector_w_lane_len'])).min(),0)
assert np.isclose((df['local_road_len'] - (df['local_w_infra_len'])).min(),0)

df['path_size'] = np.log(df['path_size'])

df.columns[-50:]

# +
if fraction == True:
    attr_list = ['path_length_km', 
                 'trail_length_km_frac', 'cycle_track_length_km_frac',
       'bike_lane_length_km_frac', 
        'longest_lowstress_component_km_frac',
       'longest_lowstress_component_w_int_km_frac', 'longest_infra_component_frac',         
                 'right_way_length_km_frac',
       'wrong_way_length_km_frac', 'abs_grade_sum',
       'abs_elev_sum', 'net_elev_sum', 'uphill_elev_sum','grade_0_2_frac', 'grade_2_5_frac',
       'grade_5_10_frac', 'grade_over_10_frac', 'grade_neg_0_2_frac',
       'grade_neg_2_5_frac', 'grade_neg_5_10_frac', 'grade_over_neg_10_frac',
       'greenspace_frac', 'neighbourhood_frac', 'mixeduse_frac',
       'employment_frac', 'shaded_len_frac', 'lighted_len_frac', 'avg_vehicle_speed',
       'local_road_len_frac', 'collector_len_frac', 'arterial_len_frac',
       'arterial_w_lane_len_frac', 'arterial_w_track_len_frac',
       'arterial_no_infra_frac', 'collector_w_lane_len_frac',
       'collector_w_track_len_frac', 'collector_no_infra_frac',
       'local_w_infra_len_frac', 'local_no_infra_frac', 'lts1_frac',
       'lts2_frac', 'lts3_frac', 'lts4_frac', 'lts_weighted_length_frac',
       'left_turns_frac', 'right_turns_frac', 'stress_straight_frac',
       'left_nosignal_frac', 'left_control_frac', 'total_turns_frac',
       'grade_over_neg_5_frac', 'grade_over_5_frac', 'path_length_km_frac',
       'collector_w_infra_len_frac', 'path_size_logit', 'path_size',  'availability']

else:
    attr_list = ['path_length_km',
       'trail_length_km', 'cycle_track_length_km', 'bike_lane_length_km',
                 'longest_lowstress_component_km',
       'longest_lowstress_component_w_int_km', 'longest_infra_component',
       'right_way_length_km', 'wrong_way_length_km', 'abs_grade_sum',
       'abs_elev_sum', 'net_elev_sum', 'uphill_elev_sum', 'grade_0_2',
       'grade_2_5', 'grade_5_10', 'grade_over_5', 'grade_over_10', 'grade_neg_0_2',
       'grade_neg_2_5', 'grade_neg_5_10', 'grade_over_neg_5',
       'grade_over_neg_10', 'greenspace', 'neighbourhood', 'mixeduse',
       'employment', 'shaded_len', 'lighted_len',
       'avg_vehicle_speed', 'local_road_len', 
         'collector_len',  'arterial_len', 
             'arterial_w_lane_len', 'arterial_w_track_len', 'collector_w_lane_len',
       'collector_w_track_len', 'collector_w_infra_len', 'local_w_infra_len', 'arterial_no_infra',
             'collector_no_infra', 'local_no_infra',
        'left_turns', 'right_turns', 'total_turns', 'stress_straight',
       'left_nosignal', 'left_control', 'lts1', 'lts2',
       'lts3', 'lts4', 'lts_weighted_length', 'path_size_logit', 'path_size', 'availability']

# -

if filter_overlapping == True:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_fraction_{}_filtered_{}_{}_percent.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, 
                                                                                            filter_overlapping,
                                                            int(similarity_threshold*100))
else:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, 
                                                                                           filter_overlapping)

# + id="ejb5xC2Af7J8"
#df['number'] = df.groupby('section_id').cumcount() + 1
pivoted_df = df.pivot(index='section_id', columns='new_path_id', values=attr_list)
pivoted_df.columns = [f'alt{col[1]}_{col[0]}' for col in pivoted_df.columns]
pivoted_df = pivoted_df.reset_index()
pivoted_df.to_csv(save_fn, index=False)
# -




