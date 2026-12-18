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

# # Choice set and map match stats tables
#
# Network attributes used in the model and their stats in the observed trips and choice set
#
# | Variable | Units | Chosen routes (mean, std dev) | Choice set (mean, std dev) |
# | -- | -- | -- | -- | 

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point
from tqdm import tqdm
import ast

num_alternatives = 42
k = 150
overall_method = "doubly_stochastic"
#overall_method = "deterministic"
filter_overlapping = False
similarity_threshold = 1
fraction = False # whether to convert variables to fraction

fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, filter_overlapping)

df = pd.read_csv(fn)

filter_high_detour = True
detour_threshold = 1.35

if filter_high_detour == True:
    map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")
    map_match_stats['detour_ratio'] = map_match_stats['matched_path_length'] / map_match_stats['shortest_path_length']
    keep_sections = map_match_stats[map_match_stats['detour_ratio'] < detour_threshold]['section_id2']
    df = df[df['section_id'].isin(keep_sections)]

assert (df['path_id'] == df['path_id'].max()).sum() == df['section_id'].unique().shape[0]


def new_attribute_columns(df):
    """
    Add some new columns combining and redefining attributes
    Also convert units to km
    """
    # define new grade bins
    df['grade_over_neg_5'] = df[['grade_neg_5_10', 'grade_over_neg_10']].sum(axis = 1)
    df['grade_over_5'] = df[['grade_5_10', 'grade_over_10']].sum(axis = 1)
    
    # group lanes and tracks for collector due to low kms
    df['collector_w_infra_len'] = df['collector_w_track_len'] + df['collector_w_lane_len']
    
    df['total_turns'] = df['left_turns'] + df['right_turns']
    #df['total_signal'] = df['left_signal'] + df['right_signal']
    
    for col in ['path_length_m', 'trail_length_m', 'cycle_track_length_m', 'bike_lane_length_m',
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
    
    # rename to km
    
    df = df.rename(columns = {'path_length_m':'path_length_km', 'trail_length_m':'trail_length_km', 
                              'cycle_track_length_m':'cycle_track_length_km', 
                         'bike_lane_length_m':'bike_lane_length_km',
           'right_way_length_m':'right_way_length_km', 'wrong_way_length_m':'wrong_way_length_km', 
            'longest_lowstress_component_m':'longest_lowstress_component_km',
                              'longest_lowstress_component_w_int_m':'longest_lowstress_component_w_int_km'})
    
    df['arterial_no_infra'] = df['arterial_len'] - (df['arterial_w_track_len'] + df['arterial_w_lane_len'])
    # sometimes for rounding reasons a small negative number pops out - set to 0
    df.loc[df['arterial_no_infra'] < 0, 'arterial_no_infra'] = 0
    
    df['collector_no_infra'] = df['collector_len'] - (df['collector_w_track_len'] + df['collector_w_lane_len'])
    df.loc[df['collector_no_infra'] < 0, 'collector_no_infra'] = 0
    
    df['local_no_infra'] = df['local_road_len'] - df['local_w_infra_len']
    
    return df


df = new_attribute_columns(df)

# observed trips are the highest path id
attributes = ['path_length_km',
       'trail_length_km', 'cycle_track_length_km', 'bike_lane_length_km',
       'arterial_len', 'arterial_w_lane_len', 'arterial_w_track_len',
      'collector_len', 'collector_w_lane_len', 'collector_w_track_len',
              'local_road_len', 'local_w_infra_len', 'wrong_way_length_km',
              'lts1', 'lts2', 'lts3', 'lts4',
              'grade_0_2', 'grade_2_5',  'grade_over_5',
       'grade_neg_0_2', 'grade_neg_2_5', 'grade_over_neg_5',
              'greenspace', 'neighbourhood', 'mixeduse', 'employment', 'shaded_len',
       'lighted_len', 'avg_vehicle_speed', 
              'left_turns', 'right_turns', 'stress_straight', 'left_nosignal',
       'left_control', 'right_control', 'signal', 'path_size_logit']


df_observed = df[df['path_id'] == df['path_id'].max()][attributes].mean(axis = 0).reset_index()

labels_dict = {'path_length_km': 'Total length', 'trail_length_km':'Trails',
           'cycle_track_length_km':'Cycle tracks', 'bike_lane_length_km':'Bike lanes',

           'avg_vehicle_speed': 'Avg vehicle speed', 'local_road_len':'Local roads',
           'collector_len':'Medium roads', 'arterial_len':'Major roads',
           'wrong_way_length_km':'Wrong way travel', 
               'grade_0_2':r'Grade 0\% to 2\%', 'grade_2_5':r'Grade 2\% to 5\%',  'grade_over_5':r'Grade $>$5\%',
       'grade_neg_0_2':r'Grade -2\% to 0\%', 'grade_neg_2_5':r'Grade -5\% to -2\%', 'grade_over_neg_5':r'Grade $<$-5\%',
               'greenspace':'Greenspace land use',
           'neighbourhood':'Neighbourhood land use', 
                'mixeduse':'Mixed land use', 'employment':'Employment land use',
           'shaded_len':'Shaded', 'lighted_len':'Lighted',
           'lts1':'LTS 1', 'lts2':'LTS 2', 'lts3':'LTS 3', 'lts4':'LTS 4',
           'left_turns': 'Left turns', 
            'right_turns':'Right turns', 'total_turns':'Total turns', 
            'stress_straight':'High stress straight', 
            'left_nosignal':'Unsignalized high-stress left', 
            'left_control':'Controlled left',
            'right_control':'Controlled right',
               'signal':'Signals',
              'arterial_w_lane_len':'Major road with bike lane', 
               'arterial_w_track_len':'Major road with cycle track',
       'collector_w_lane_len':'Medium road with bike lane', 
               'collector_w_track_len':'Medium road with cycle track', 
               'local_w_infra_len':'Local road with bike infra',
              'path_size_logit':'Path size correction logit'}

units_dict = {'path_length_km': 'km', 'trail_length_km':'km',
           'cycle_track_length_km':'km', 'bike_lane_length_km':'km',

           'avg_vehicle_speed': 'km/h', 'local_road_len':'km',
           'collector_len':'km', 'arterial_len':'km',
           'wrong_way_length_km':'km', 
               'grade_0_2':'km', 'grade_2_5':'km',  'grade_over_5':'km',
       'grade_neg_0_2':'km', 'grade_neg_2_5':'km', 'grade_over_neg_5':'km',
               'greenspace':'km',
           'neighbourhood':'km', 
                'mixeduse':'km', 'employment':'km',
           'shaded_len':'km', 'lighted_len':'km',
           'lts1':'km', 'lts2':'km', 'lts3':'km', 'lts4':'km',
           'left_turns': 'no.', 
            'right_turns':'no.', 'total_turns':'no.', 
            'stress_straight':'no.', 
            'left_nosignal':'no.', 
            'left_control':'no.',
            'right_control':'no.',
               'signal':'no.',
              'arterial_w_lane_len':'km', 
               'arterial_w_track_len':'km',
       'collector_w_lane_len':'km', 
               'collector_w_track_len':'km', 
               'local_w_infra_len':'km'}

df_observed['std'] = df[df['path_id'] == df['path_id'].max()][attributes].std(axis = 0).reset_index()[0]

df_observed = df_observed.rename(columns = {0:'mean'})

df_observed['variable'] = df_observed['index'].map(labels_dict)
df_observed['units'] = df_observed['index'].map(units_dict)

df_observed[['mean', 'std']] = df_observed[['mean', 'std']].round(2)

df_observed.loc[df_observed['index'] == 'path_size_logit',['mean', 'std']] = np.nan

df_observed[['variable', 'units', 'mean', 'std']].to_csv('observed_trip_attribute_stats.csv', index = None)

# Load a set of choice sets to compare

# +
# deterministic choice set
fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(27, 
                                                            "deterministic", 26, filter_overlapping)

df1 = pd.read_csv(fn)
# -

# filter detour ratio
df1 = df1[df1['section_id'].isin(keep_sections)]

df1 = new_attribute_columns(df1)

# +
df_choiceset = df1[df1['path_id'] != df1['path_id'].max()][attributes].mean(axis = 0).reset_index()

df_choiceset['std'] = df1[df1['path_id'] != df1['path_id'].max()][attributes].std(axis = 0).reset_index()[0]

df_choiceset = df_choiceset.rename(columns = {0:'mean'})

df_choiceset[['mean_26', 
              'std_26']] = df_choiceset[['mean', 'std']].round(2)

df_observed = df_observed.merge(df_choiceset.drop(columns = ['mean', 'std']), on = 'index')
# -

for num_alternatives in [42, 82, 122]:
    fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, filter_overlapping)
    df = pd.read_csv(fn)

    df = new_attribute_columns(df)

    df_choiceset = df[df['path_id'] != df['path_id'].max()][attributes].mean(axis = 0).reset_index()

    df_choiceset['std'] = df[df['path_id'] != df['path_id'].max()][attributes].std(axis = 0).reset_index()[0]

    df_choiceset = df_choiceset.rename(columns = {0:'mean'})

    df_choiceset[['mean_{}'.format(num_alternatives), 
                  'std_{}'.format(num_alternatives)]] = df_choiceset[['mean', 'std']].round(2)

    df_observed = df_observed.merge(df_choiceset.drop(columns = ['mean', 'std']), on = 'index')

df_observed = df_observed[['variable', 'units', 'mean', 'std', 'mean_26', 'std_26', 'mean_42', 'std_42', 'mean_82', 'std_82', 
             'mean_122', 'std_122']]
df_observed.to_csv("attribute_stats_table.csv",sep = ',', index = None)


# ENHANCEMENT: Make fancy table formatting following Pedal Poll method.

def format_model_table(df):
    """
    LaTeX formatting for model results table

    df should have columns ['variable', 'units', 'mean', 'std', 'mean_26', 'std_26',
       'mean_42', 'std_42', 'mean_82', 'std_82', 'mean_122', 'std_122']

    """
    
    # add extra rows for headers
    len_curr = len(df)

    df.loc[len_curr + 1] = [r'\textbf{Infrastructure and road class}'] + [np.nan]*11
    df.loc[len_curr + 2] = [r'\textbf{Level of Traffic Stress}'] + [np.nan]*11 
    df.loc[len_curr + 3] = [r'\textbf{Grade}'] + [np.nan]*11 
    df.loc[len_curr + 4] = [r'\textbf{Land use}'] + [np.nan]*11 
    df.loc[len_curr + 5] = [r'\textbf{Turns}'] + [np.nan]*11 

    # indent variables
    attributes = ['Trails','Cycle tracks','Bike lanes','Major roads','Major road with bike lane','Major road with cycle track',
                  'Medium roads','Medium road with bike lane','Medium road with cycle track','Local roads',
                 'Local road with bike infra',
 'LTS 1','LTS 2','LTS 3','LTS 4',
 'Grade 0\\% to 2\\%','Grade 2\\% to 5\\%','Grade $>$5\\%','Grade -2\\% to 0\\%','Grade -5\\% to -2\\%','Grade $<$-5\\%',
 'Greenspace land use','Neighbourhood land use','Mixed land use','Employment land use',
 'Left turns',
 'Right turns',
 'High stress straight',
 'Unsignalized high-stress left',
 'Controlled left',
 'Controlled right',
 'Signals']

    for var in attributes:
        df.loc[df['variable'] == var, 'variable'] = r'\hspace{3mm} ' + var

    sort_order = [0, 39, 1,2,3,4,5,6,7,8,9,10, 11, 12, 40, 13, 14, 15, 16, 
              41, 17, 18, 19, 20, 21, 22, 42, 23, 24, 25, 26, 
              43, 30, 31, 32, 33, 34, 35, 36, 
              27, 28, 29, 37]
        
    df['sort'] = sort_order
    df['sort2'] = df.index.map(dict(zip(sort_order, df.index)))
    
    return df


df2 = format_model_table(df_observed)

df2.sort_values(by = 'sort2').drop(columns = ['sort', 'sort2']).to_csv("attribute_stats_table.csv",sep = ',', index = None)

# ### Supplementary figure

map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")

map_match_stats = map_match_stats[map_match_stats['shortest_path_length'] > 0]

map_match_stats['detour_ratio'] = map_match_stats['matched_path_length'] / map_match_stats['shortest_path_length']

step = 0.02
start = 1
freqs, bins = np.histogram(map_match_stats['detour_ratio'], bins = np.arange(start -(step/2)*3, 16+ (step/2), step))

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.plot(bins[:-1], np.cumsum(freqs))

#ax.axhline(np.sum(freqs)*0.9, color = 'k', linestyle = '--')
ax.axvline(np.quantile(map_match_stats['detour_ratio'], 0.5), 
           color = 'k', linestyle = '-.', label = '50th percentile')
ax.axvline(np.quantile(map_match_stats['detour_ratio'], 0.85), 
           color = 'k', linestyle = '--', label = '85th percentile')
ax.axvline(np.quantile(map_match_stats['detour_ratio'], 0.95), 
           color = 'k', linestyle = ':', label = '95th percentile')

ax.set_xlabel("Detour ratio")
ax.set_ylabel("Cumulative number of trips")

ax.legend()

ax.set_xlim(0.9, 3)
ax.set_ylim(0,)
plt.tight_layout()
plt.savefig("detour_ratio_thresholds.png", dpi = 300)
plt.savefig("detour_ratio_thresholds.pdf", dpi = 300)
# -


