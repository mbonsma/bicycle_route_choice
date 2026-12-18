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

# # Calculate trip metrics
#
# For choice set and actual route, calculate:
# - [x] Trip length
# - [x] Distance in each lts category
# - [x] LTS-weigthed length
# - [x] Path size correction factor
# - [x] Distance of different types of cycling infrastructure
# - [x] Number of turns, direction of turns (signalized, unsignalized, stop signs)
# - [x] Land use attributes

import pandas as pd
import numpy as np
import ast, glob
import geopandas as gpd
from tqdm import tqdm
from matplotlib import pyplot as plt
from itertools import groupby

from functions import (create_simplified_graph_from_network, get_start_and_end_nodes, 
                        edges_to_nodes, nodes_to_edges, deduplicate)

from functions import calculate_metrics, edges_to_centreline_fn

# suppress dataframe is fragmented warning
from warnings import simplefilter
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

# ## Load data

matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

#overall_method = "deterministic"
overall_method = "doubly_stochastic"
k = 150

if overall_method == "deterministic":
    choice_sets = pd.read_csv("deterministic_path_nodes.csv")
    #Keeping these 26 attributes for behavioural interpretation
    keep_weights = ['length', # prefer shortest
     'lts_weighted_length', # prefer lowest lts-weighted
     'abs_elevation_change', # prefer flat paths
     'unshaded_length', # prefer shade
     'speed_length', # prefer low vehicle speed
     'trail_len', # avoid trails
     'not_trail_len', # prefer trails
     'not_cycle_track_len', # prefer cycle tracks
     'not_bike_lane_len', # prefer bike lanes
     'not_any_infra_len', # prefer any cycling infrastructure
     'arterial_len', # avoid arterials
     'not_arterial_len', # prefer arterials
     'collector_len', # avoid collectors
     'not_collector_len', # prefer collectors
     'local_len', # avoid local roads
     'not_local_len', # prefer local roads
     'not_any_greenspace_len', # prefer greenspace
     'not_light_len', # prefer light
     'neighbourhood_len', # avoid neighbourhoods
     'not_neighbourhood_len', # prefer neighbourhoods
     'MixedUse_len', # avoid mixeduse
     'not_MixedUse_len', # prefer mixed use
     'employment_len', # avoid employment
     'not_employment_len',  # prefer employment
     'oneway_weight', # avoid wrongway travel
     'turn_minimizing'] # minimize turns

    choice_sets = choice_sets[choice_sets['method'].isin(keep_weights)]
    k = len(keep_weights)

if overall_method == "doubly_stochastic":
    if k == 60:
        choice_sets = pd.read_csv("doubly_stochastic_path_nodes.csv")
        choice_sets['method'] = 'doubly_stochastic'
    else:
        choice_sets = pd.read_csv("doubly_stochastic_path_nodes_k_{}.csv".format(k))
        choice_sets['method'] = 'doubly_stochastic'

print(choice_sets.shape)

print(choice_sets['section_id'].unique().shape)

nodes_df = gpd.read_file("data/lts_cycling_2023_nodes_w_lts.geojson")
nodes_df['y'] = nodes_df.geometry.y
nodes_df['x'] = nodes_df.geometry.x

# ## Process network file

from functions import process_trip_metrics

# +
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

# set code to 0 for not one way - was sometimes NaN
lts.loc[lts['oneway_dir_code_desc'] == 'Not One-Way', 'oneway_dir_code'] = 0

# in metres if using utm crs
lts['length'] = lts.length

# includes Parks and Natural areas from the land use dataset
greenspace_cols = ['Parks', 'Natural areas', 'Cemetery', 'Park', 'Golf Course',
       'Hydro Field/Utility Corridor', 'Building Grounds', 'Open Green Space',
       'Orphaned Space', 'Civic Centre Square', 'Boulevard', 'Traffic Island',
       'Cul de Sac']

feature_code_desc = pd.read_csv("data/network_components/feature_code_desc.csv")

lts = lts.merge(feature_code_desc, on = 'feature_code', how = 'left')

# create parameters to use as weights in shortest path search
lts['length'] = lts.length # in metres
lts['adjusted_grade'] = lts['grade']
lts['adjusted_grade'] = lts.loc[lts['grade'] > 0.2, 'adjusted_grade'] = 0.2
lts['adjusted_grade'] = lts.loc[lts['grade'] < -0.2, 'adjusted_grade'] = -0.2
lts['abs_grade'] = np.abs(lts['adjusted_grade'])
lts['abs_elevation_change'] = np.abs(lts['elevation_change']) # metres
lts['unshaded_length'] = (1-lts['shade']) * lts['length']
lts['unshaded'] = 1 - lts['shade']
lts['any_greenspace'] = np.any(lts[greenspace_cols] == 1, axis = 1)
lts['no_greenspace_length'] = (1-lts['any_greenspace']) * lts['length']

from functions import simplify_network

lts_simple = simplify_network(lts)

# define infrastructure categories
trail = ['Multi-Use Trail', 'Multi-Use Trail - Entrance', 'Multi-Use Trail - Boulevard', 'Multi-Use Trail - Existing Connector',
          'Multi-Use Trail - Existing Connector']
cycle_track = ['Cycle Track', 'Bi-Directional Cycle Track', 'Cycle Track - Contraflow']
bike_lane = ['Bike Lane', 'Bike Lane - Contraflow', 'Bike Lane - Buffered']

total_trail_km = lts[(lts['INFRA_HIGH'].isin(trail)) | (lts['feature_code_desc'].isin(['Trail', 'Walkway']))]['length'].sum() /1000
total_bikelane_km = lts[lts['INFRA_HIGH'].isin(bike_lane)]['length'].sum()/1000
total_cycletrack_km = lts[lts['INFRA_HIGH'].isin(cycle_track)]['length'].sum()/1000


# ## Process choice sets and observed trips
#
# Add observed trips and drop choice set trips that are duplicates of observed.

def combine_observed_and_choice_set(matched_routes_df, choice_sets, overall_method, k):
    """
    Add observed trips to choice set.
    Converts centreline edges to path nodes for the observed trip,
    and also adds centreline edges for the choice set. 
    Because there are some parallel edges in the full road network, 
    the node list does not uniquely identify the matched path. 
    Choice sets are generated with the simplified network where only 
    the shortest of two parallel edges is retained. 
    For unambiguous identification of the matched route, we must use the 
    centreline IDs.    
    """

    # get node list for list of centreline edges
    # modified to use apply instead of iterrows: 2 min instead of 3:11
    matched_routes_df = matched_routes_df[matched_routes_df['section_id'].isin(choice_sets['section_id'])]
    matched_routes_df['route_list'] = matched_routes_df['route'].apply(lambda x: ast.literal_eval(x))
    nodes = matched_routes_df['section_id'].apply(lambda x: get_start_and_end_nodes(x, matched_routes_df, lts))
    matched_routes_df[['start_node', 'end_node']] = nodes.to_list()
    matched_routes_df['path_nodes1'] = matched_routes_df.apply(lambda x: 
                                        edges_to_nodes(x['route_list'], x['start_node'], x['end_node'], lts), 
                                        axis = 1)
    matched_routes_df['path_nodes'] = matched_routes_df['path_nodes1'].apply(lambda x: [int(i) for i in x])

    # create observed route dataframe to combine with choice set
    path_df_matched = matched_routes_df[['section_id', 'path_nodes']]
    path_df_matched['path_id'] = choice_sets['path_id'].max() + 1
    path_df_matched['method'] = 'observed'

    # put the observed first so they are kept when duplicates are dropped
    choice_sets = pd.concat([path_df_matched, choice_sets])

    # convert path nodes list to string-like for consistency
    choice_sets['path_nodes'] = choice_sets['path_nodes'].apply(lambda x: str(x))
    # make all path nodes integers for correct duplicate comparisons
    choice_sets['path_nodes'] = choice_sets['path_nodes'].apply(lambda x: str([int(j) for j in eval(x)]))

    # get centreline edges for choice set
    choice_sets['path_nodes_list'] = choice_sets['path_nodes'].apply(lambda x: eval(x))
    choice_sets['edges'] = choice_sets['path_nodes_list'].apply(lambda x: nodes_to_edges(x))

    # Use lts_simple for this, otherwise the mapping from edge to centreline ID is not many to 1, it is potentially many to many.
    edges_to_centreline = pd.concat([lts_simple[['edge1', 'centreline_id']].rename(columns = {'edge1':'edge'}),
          lts_simple[['edge2', 'centreline_id']].rename(columns = {'edge2':'edge'})]).drop_duplicates()

    edges_to_centreline_dict = dict(zip(edges_to_centreline['edge'], edges_to_centreline['centreline_id']))
    choice_sets['centreline_ids'] = choice_sets['edges'].apply(lambda x: edges_to_centreline_fn(x, edges_to_centreline_dict))

    # if last edge is repeated, trim it, preserving edge order otherwise
    matched_routes_df['route_list_trimmed'] = matched_routes_df['route_list'].apply(
            lambda x: x[:-2] + deduplicate(x[-2:]))

    # For the observed trips, use the original matched list of centreline IDs
    choice_sets = choice_sets.merge(matched_routes_df[['section_id', 'route_list_trimmed']], how = 'left')
    choice_sets.loc[choice_sets['method'] != 'observed', 'route_list_trimmed'] = np.nan
    choice_sets['route_list_trimmed'] = choice_sets['route_list_trimmed'].fillna(choice_sets['centreline_ids'])
    choice_sets['centreline_ids'] = choice_sets['route_list_trimmed']
    
    # remove duplicates if same trip as observed exists in the choice set, keeping observed trip
    choice_sets = choice_sets.drop_duplicates(subset = ['section_id','path_nodes'], keep = 'first')

    # check that all observed trips are retained
    assert choice_sets[choice_sets['method'] == 'observed'].shape[0] == choice_sets['section_id'].unique().shape[0]

    # resort by section id
    choice_sets = choice_sets.sort_values(by = ['section_id', 'path_id'])

    # check that all routes in the same section have the same start node - by definition they should
    choice_sets['start_node'] = choice_sets['path_nodes'].apply(lambda x: eval(x)[0])
    assert np.all(choice_sets.groupby('section_id')['start_node'].unique().apply(len) == 1)

    choice_sets = choice_sets.drop(columns = ['route_list_trimmed', 'path_nodes_list', 'start_node', 'edges'])
    choice_sets.to_csv("{}_path_nodes_w_observed_k_{}.csv".format(overall_method,k), index = None)



# this takes about 3 min to run
combine_observed_and_choice_set(matched_routes_df, choice_sets, overall_method, k)

choice_sets = pd.read_csv("{}_path_nodes_w_observed_k_{}.csv".format(overall_method, k))

# index for path id of matched route: choice set now includes observed route
matched_route_id = choice_sets['path_id'].max()

choice_sets.shape

# check size of choice set - if just one alternative per method, remove (these are single-segment matches)
choice_set_sizes = choice_sets.groupby('section_id')['path_id'].count().reset_index()

choice_set_sizes.shape[0]

# +
# choice set size
fig, ax = plt.subplots()

ax.hist(choice_set_sizes['path_id'], bins = 22);

plt.tight_layout()
plt.savefig("choice_set_size_{}_k_{}_filtered_False.png".format(overall_method, k), dpi = 200)
# -

# ### Turns, grade, and wrongway - setup

from functions import calculate_turns, add_bearing, calculate_bearing, calculate_turns_from_nodes, add_grade_and_wrongway

# +
G = create_simplified_graph_from_network(lts, weights=['length'])

# create a directed copy of the graph to use for wrong-way travel & turns
G_dir = G.to_directed()
# -

# Add bearing attribute to graph edges

G_dir = add_bearing(G_dir, nodes_df)

# Add wrongway travel and grade to graph

# set grade to 0 in cases where it is missing - happened at the very edge due to missing data
lts.loc[lts['grade'].isna(), 'grade'] = 0

G_dir = add_grade_and_wrongway(G_dir, lts)

turn_types = calculate_turns(G_dir)

node2lts = dict(zip(nodes_df['node_id'], nodes_df['intersection_lts']))
node2ltsmessage = dict(zip(nodes_df['node_id'], nodes_df['intersection_lts_message']))
node2sig = dict(zip(nodes_df['node_id'], nodes_df['signal_PX']))
node2osm = dict(zip(nodes_df['node_id'], nodes_df['osm_control']))

all_edges = pd.concat([lts_simple[['edge1', 'lts']].rename(columns 
                                                    = {'edge1':'edge'}), lts_simple[['edge2', 'lts']].rename(columns 
                                                    = {'edge2':'edge'})], axis = 0).drop_duplicates()

edge2lts = dict(zip(all_edges['edge'], all_edges['lts']))

# ## Calculate trip metrics for choice set

choice_sets.shape

# 11 minutes for 40,000 trips

# Can probably convert calculate_trip_metrics to use apply instead - think about how to do this.
#

from functions import path_grade_and_wrongway

# +
# these trips have a shortest path length of 1 segment - remove
remove_sections = ["64a3fddf6bf5913304eff141", "64a6dfe56fc294b3e0afc0df0"]

choice_sets = choice_sets[~choice_sets['section_id'].isin(remove_sections)]
# -

df = []
assertion_error_ids = []
for i, row in tqdm(choice_sets.iterrows()):
    section_id = row['section_id']
    
    path_nodes = eval(row['path_nodes'])
    # this is a list of centreline IDs returned by the matching algorithm in the case of the observed trip
    centreline_edges = eval(row['centreline_ids'])
        
    # get indices of centreline edges 
    orig_indexes = lts.reset_index().set_index('centreline_id').loc[centreline_edges, 'index']
    # select edges in order to make path gdf in correct order
    path_gdf = lts.loc[orig_indexes]

    start_node = path_nodes[0]
    end_node = path_nodes[-1]

    # grade and wrong way travel
    grades, lengths2, wrongway_edges = path_grade_and_wrongway(path_nodes, G_dir)
    lengths = np.array(path_gdf['length']) # use path_gdf in case of loops - correct total path length
    dist_rightway = lengths[wrongway_edges == 0].sum()
    dist_wrongway = lengths[wrongway_edges == 1].sum()

    grade_0_2 = lengths[(grades > 0) & (grades <= 0.02)].sum()
    grade_2_5 = lengths[(grades > 0.02) & (grades <= 0.05)].sum()
    grade_5_10 = lengths[(grades > 0.05) & (grades <= 0.1)].sum()
    grade_over_10 = lengths[(grades > 0.1)].sum()
    grade_neg_0_2 = lengths[(grades <= 0) & (grades > -0.02)].sum()
    grade_neg_2_5 = lengths[(grades > -0.05) & (grades <= -0.02)].sum()
    grade_neg_5_10 = lengths[(grades > -0.1) & (grades <= -0.05)].sum()
    grade_over_neg_10 = lengths[(grades <= -0.1)].sum()
    net_elev_sum = (grades*lengths).sum()
    # power expenditure increases approximately linearly with grade, so do a grade-weighted distance like lts-weighted distance.
    # ignore downhill (set to a value of 0)
    # this is essentially equivalent to counting the cumulative elevation climb, since grade * distance = elevation change
    uphill_elevation_sum = (grades*lengths)[grades*lengths > 0].sum()
    
    (length, lts_length, trail_length, cycle_track_length, bike_lane_length, 
             longest_lowstress_component, longest_lowstress_component_w_int, longest_infra_component,
            abs_grade_sum, abs_elev_sum, 
            greenspace_len, neighbourhood_len, mixeduse_len, employment_len,
            shaded_len, lighted_len, local_road_len, collector_len, arterial_len, 
            arterial_lane_len, arterial_track_len, collector_lane_len, collector_track_len,
            local_infra_len,
           avg_vehicle_speed) = calculate_metrics(path_gdf)

    
    assert np.isclose(dist_rightway + dist_wrongway, length)
    assert np.isclose(lengths.sum(), length)
    assert np.isclose(grade_0_2 + grade_2_5 + grade_5_10 + grade_over_10 
                     + grade_neg_0_2 + grade_neg_2_5 + grade_neg_5_10 + grade_over_neg_10,
                     length)
    try: # check how many don't line up still - should be a very small fraction
        assert np.all(np.isclose(lengths, lengths2))
    except AssertionError:
        assertion_error_ids.append(section_id)

    # collect stats
    df.append({'section_id':section_id,
              'path_id':row['path_id'],
              'start_node':start_node,
              'end_node':end_node,
              'path_length_m':length,
              'trail_length_m':trail_length,
               'cycle_track_length_m':cycle_track_length,
               'bike_lane_length_m':bike_lane_length,
               'longest_lowstress_component_m':longest_lowstress_component,
               'longest_lowstress_component_w_int_m':longest_lowstress_component_w_int, 
               'longest_infra_component':longest_infra_component,
               'right_way_length_m':dist_rightway,
               'wrong_way_length_m':dist_wrongway,
               'abs_grade_sum':abs_grade_sum,
               'abs_elev_sum':abs_elev_sum, # sum of absolute values of all elevation change = cumulative absolute displacement
               'net_elev_sum':net_elev_sum, # sum of elevation change - net total displacement
               'uphill_elev_sum':uphill_elevation_sum, # cumulative uphill in metres
               'grade_0_2':grade_0_2, # these are all measured as length in each bin
               'grade_2_5':grade_2_5,
               'grade_5_10':grade_5_10,    
               'grade_over_10':grade_over_10,
               'grade_neg_0_2':grade_neg_0_2,
               'grade_neg_2_5':grade_neg_2_5,
               'grade_neg_5_10':grade_neg_5_10,    
               'grade_over_neg_10':grade_over_neg_10,
               'greenspace':greenspace_len,
               'neighbourhood':neighbourhood_len,
               'mixeduse':mixeduse_len,
               'employment':employment_len,
               'shaded_len':shaded_len,
               'lighted_len':lighted_len,
               'avg_vehicle_speed':avg_vehicle_speed,
               'local_road_len':local_road_len, 
               'collector_len':collector_len, 
               'arterial_len':arterial_len,
               'arterial_w_lane_len':arterial_lane_len,
               'arterial_w_track_len':arterial_track_len,
               'collector_w_lane_len':collector_lane_len,
               'collector_w_track_len':collector_track_len,
               'local_w_infra_len':local_infra_len,
               'method':row['method']
               })
    # add lts lengths
    df[-1].update(dict(zip(lts_length.index, lts_length.values)))
    

print(len(assertion_error_ids)) # this should be small - only for observed trips with a parallel edge somewhere

# fill missing lts values with 0
trip_metrics_choice_set = process_trip_metrics(df)

# save before path size correction computation
#trip_metrics_choice_set.to_csv("data/trip_metrics_stochastic_paths_noise_{}.csv".format(noise), index = None)
trip_metrics_choice_set.to_csv("data/trip_metrics_{}_k_{}.csv".format(overall_method, k), index = None)

# #### Turns - choice set
#
# Save only the summary of turn info

from functions import summarize_turns

# 61,000 paths in choice set, 292 iterations in 1 min = 3.5 hours to run
#
# Took 6:31 hours on Dell laptop, but new version of function is much faster - took only 3:30 (mins) on Dell laptop

turns_df_list_choiceset = []
turns_df_summary = []
count = 0
for i, row in tqdm(choice_sets.iterrows()):
    #if count > 25:
    #    break
    section_id = row['section_id']
    path_id = row['path_id']
    # this is a list of centreline IDs returned by the matching algorithm
    try:
        path_nodes = ast.literal_eval(row['path_nodes'])
    except:
        path_nodes = eval(row['path_nodes'])
    
    start_node = path_nodes[0]
    end_node = path_nodes[-1]

    # use lts simple to avoid parallel edges
    turns_df = calculate_turns_from_nodes(path_nodes, nodes_df, lts_simple, turn_types, G, 
                                            node2lts, node2ltsmessage, node2sig, node2osm, edge2lts)
    turns_df['section_id'] = section_id
    turns_df['path_id'] = path_id

    # set turn to 'none' if only two segments intersecting and no traffic control
    turns_df.loc[(turns_df['turn_dir'].isin(['left', 'right'])) 
                & (turns_df['num_intersecting_edges'] == 2)
                & (turns_df['signal_type'] == 'none'), 'turn_dir'] = 'none'
    
    turns_df_list_choiceset.append(turns_df)

    summary_df = summarize_turns(turns_df)
    summary_df['path_id'] = path_id
    # calculate summary stats
    turns_df_summary.append(summary_df)
    count += 1


pd.concat(turns_df_summary).shape

pd.concat(turns_df_summary).to_csv("data/{}_k_{}_turn_summary.csv".format(overall_method,k), index = None)

# ## Compile all trip statistics

trip_metrics_choiceset = pd.read_csv("data/trip_metrics_{}_k_{}.csv".format(overall_method, k))

# Add turn statistics

turn_summary_choiceset = pd.read_csv("data/{}_k_{}_turn_summary.csv".format(overall_method,k))

trip_metrics_choiceset = trip_metrics_choiceset.merge(turn_summary_choiceset, 
                                                      on = ['section_id', 'path_id'], how = 'left')

np.any(trip_metrics_choiceset.isna())

# fill missing lts values with 0
trip_metrics = trip_metrics_choiceset.fillna(0)

# group by section and order by path ID
trip_metrics = trip_metrics.sort_values(by = ['section_id', 'path_id'])

assert np.all(np.isclose(trip_metrics['lts_weighted_length'],(trip_metrics['lts1']*1 
                                       + trip_metrics['lts2']*2
                                       + trip_metrics['lts3']*3
                                       + trip_metrics['lts4']*4)))

# save before path size correction computation
trip_metrics.to_csv("data/trip_metrics_{}_k_{}_no_PSL.csv".format(overall_method,k), index = None)


# ## Path size correction

# Path size correction: $$PSC_k = -\sum_{a \in \Gamma_k} \left(\frac{L_a}{L_k} \text{ln} \sum_{l \in C}\delta_{al} \right) $$
#
# where $L_a$ is the length of segment $a$ in path $k$, $L_k$ is the total length of the path, $\Gamma_k$ is the set of links in path $k$, $\delta_{al} = 1$ if segment $a$ is in path $l$ and 0 otherwise, and $C$ is the choice set. (Prato, 2009).

# If link $a$ is unique in the choice set (present only once), then the path size correction term for that link is 0. If the entire path is unique, the PSC term is 0. 
#
# The more times link $a$ appears in the choice set and/or the longer the link is, the more negative the PSC term (minus sign out front). So as it is, it makes the utility more negative the more overlap, so we should expect a positive coefficient in the result. Otherwise, the negative cancels out. 

def path_size_logit(path_gdf):
    """
    Path size logit term from Prato 2009

    Inputs:
    path_gdf : geodataframe of the chosen path with a column 'length' for segment length 
            and a column 'delta_al' for the number of times that segment appears in the choice set in total.
            'delta_al' is an integer ranging from 1 to the size of the choice set. The value in the column
            'delta_al' is the sum over delta_al in the formula: the sum over the choice set has already
            been applied.
    Returns: path size correction term for the route in path_gdf. This factor ranges from 0 to 1, then a logarithm is applied.
    """
    return np.sum((path_gdf['length'] / path_gdf['length'].sum()) * (1/ path_gdf['delta_al']))
    


def path_size_corr(path_gdf):
    """
    Path size correction logit term from Prato 2009

    Inputs:
    path_gdf : geodataframe of the chosen path with a column 'length' for segment length 
            and a column 'delta_al' for the number of times that segment appears in the choice set in total.
            'delta_al' is an integer ranging from 1 to the size of the choice set. The value in the column
            'delta_al' is the sum over delta_al in the formula: the sum over the choice set has already
            been applied.
    Returns: path size correction factor for the route in path_gdf. This factor ranges from -inf to 0.
    """

    return -np.sum((path_gdf['length'] / path_gdf['length'].sum()) * np.log(path_gdf['delta_al']))


# **Load choice sets**

choice_sets = pd.read_csv("{}_path_nodes_w_observed_k_{}.csv".format(overall_method,k))

choice_sets.shape

# +
# these trips have a shortest path length of 1 segment - remove
remove_sections = ["64a3fddf6bf5913304eff141", "64a6dfe56fc294b3e0afc0df0"]

choice_sets = choice_sets[~choice_sets['section_id'].isin(remove_sections)]
# -

# ### Additional filtering for choice sets
#
# Here, we can apply different filtering protocols for the choice sets to adjust the level of overlap or trim the overall size.

from functions import calculate_path_membership, calculate_choice_set_overlap, remove_overlapping_routes

filter_overlapping = False # if true, remove choice set members that overlap above some threshold
similarity_threshold = 0.8
keep_observed = True
trim_choice_set_size = True # if true, remove choice set members with path id above some threshold
trim_threshold = 35 # originally 60 alternatives (v1) or 100 (v2) were generated in doubly-stochastic method + turn-minimizing trip (ID 60)

num_alternatives = choice_sets['path_id'].max() + 1

if trim_choice_set_size == True:
    choice_sets = pd.concat([choice_sets[choice_sets['path_id'] < trim_threshold], 
                             choice_sets[choice_sets['path_id'].isin([num_alternatives -2, # keep turn-miniziming trip
                                                                      num_alternatives -1])]]) # keep observed trip

choice_sets = choice_sets.sort_values(by = ['section_id', 'path_id'])

choice_sets.shape

# When duplicates are initially dropped, the first occurrence is retained, so it should not be affected by dropping members off the end of the choice set.
#
# For the filtering of overlapping, I am currently performing the filtering on the full choice set before trimming off the end (if applicable). This will probably give a different result than if we trimmed first and then did the overlapping filtering, since the amount of overlap is dependent on all other members of the choice set.  

if filter_overlapping == True: # filter choice sets for overlap
    try:
        overlap_df = pd.read_csv("data/choice_set_internal_overlap_{}_k_{}.csv".format(overall_method,k))
    except:
        calculate_choice_set_overlap(choice_sets, overall_method, k) # important: include the observed trip in choice_sets


def filter_overlapping_routes(choice_sets, overall_method, overlap_df, save_fn, lts_simple,
                              similarity_threshold=0.9, keep_observed=True):
    """
    Iteratively remove routes from choice sets until no route overlaps more 
    than similarity_threshold with any other route in the choice set.
    This process should be iterative because the amount of overlap changes as routes are removed. 
    This function is mostly controlling the loop, the actual removal happens in remove_overlapping_routes().
    
    Inputs:
    choice_sets : dataframe of choice sets for each trip. 
    overall_method : label for saving the dataframe of overlaps
    overlap_df : initial overlap for all members of choice set (with exact duplicates removed)
    similarity_threshold : remove routes until no route has a higher overlap than similarity_threshold with any other route
    keep_observed : if keep_observed == True, force the observed route to be retained in the choice set. 
                    Otherwise, it may get removed due to high overlap.
    
    """
    section_ids = []
    routes_removed_list = []
    overlap_df_trimmed = []

    choice_sets = choice_sets.drop_duplicates(subset = ['section_id','path_nodes'], keep = 'first')
    # check that observed trip is retained
    assert (choice_sets['method'] == 'observed').sum() == choice_sets['section_id'].unique().shape[0]

    num_alternatives = choice_sets['path_id'].max() + 1 # add 1 for python indexing
    
    for section_id, choice_set in tqdm(choice_sets.groupby('section_id')):
    
        if overlap_df['section_id'].str.contains(section_id).sum() == 0:
            continue # skipped earlier
        if len(choice_set) < 2: # will be dropping anyway
            continue
    
        choice_set_gdf = calculate_path_membership(choice_set, num_alternatives, lts_simple)
        overlap_subdf = overlap_df[overlap_df['section_id'] == section_id]
        choice_set_gdf_trim = choice_set_gdf.copy()
        choice_set_gdf_trim, overlap_subdf, routes_removed = remove_overlapping_routes(choice_set_gdf_trim, 
                                                                                       overlap_subdf,
                                                                                      num_alternatives,
                                                                                      similarity_threshold, 
                                                                                      keep_observed)
    
        section_ids += [section_id]*len(routes_removed)
        routes_removed_list.append(routes_removed)
        overlap_subdf['section_id'] = section_id
        overlap_df_trimmed.append(overlap_subdf)

    # add back method info
    overlap_df_trimmed = pd.concat(overlap_df_trimmed).merge(overlap_df[['section_id', 'path_id']],
                                    on = ['section_id', 'path_id'], how = 'left')
    if keep_observed == True:
        assert overlap_df_trimmed['section_id'].unique().shape[0] == (overlap_df_trimmed['method'] == 'observed').sum()
    
    overlap_df_trimmed.to_csv(save_fn, index = None)


num_alternatives_save = len(np.sort(choice_sets['path_id'].unique()))
print(num_alternatives_save)

if filter_overlapping == True:
    if trim_choice_set_size == True:
        fn = "data/{}_choice_set_internal_overlap_filtered_{}percent_{}_alternatives.csv".format(overall_method,
                                                                                                int(similarity_threshold*100),
                                                                                                num_alternatives_save)
    else:
        fn = "data/{}_choice_set_internal_overlap_filtered_{}percent.csv".format(overall_method,
                                                                                                int(similarity_threshold*100))
    try:
        overlap_df_trimmed = pd.read_csv("data/{}_choice_set_internal_overlap_filtered_{}percent.csv".format(overall_method,
                                                                                                int(similarity_threshold*100)))
        print("reading existing overlap file")
    except:
        print("filtering choice set for overlap")
        filter_overlapping_routes(choice_sets, overall_method, overlap_df, fn, lts_simple,
                                  similarity_threshold=similarity_threshold, 
                                  keep_observed=True)
        overlap_df_trimmed = pd.read_csv(fn)
    

if filter_overlapping == True:
    if overall_method == "deterministic":
        fn = "data/deterministic_choice_set_internal_overlap_filtered_80percent.csv"
    
    if overall_method == "doubly_stochastic":
        if trim_choice_set_size == True:
            fn = "data/{}_choice_set_internal_overlap_filtered_{}percent_{}_alternatives.csv".format(overall_method,
                                                                                                int(similarity_threshold*100),
                                                                                                num_alternatives_save)
        else: 
            fn = "data/doubly_stochastic_choice_set_internal_overlap_filtered_{}percent.csv".format(int(similarity_threshold*100))
        
    overlap_df_trimmed = pd.read_csv(fn)
            
    # filter to non-overlapping
    df = overlap_df_trimmed[['section_id', 'path_id']].merge(choice_sets, on = ['section_id', 'path_id'], how = 'left')
    if keep_observed == False:
        # add back in the observed trips
        choice_sets = pd.concat([choice_sets[choice_sets['method'] == 'observed'], df])
    else:
        choice_sets = df

    if trim_choice_set_size == True:
        choice_sets = choice_sets.dropna(subset = 'path_nodes')
    else:
        assert choice_sets['path_nodes'].isna().sum() == 0

plt.plot(choice_sets['path_id'].value_counts().reset_index().sort_values(by = 'path_id')['count'].values)

choice_sets.shape

# this should not change anything with updated code
choice_sets = choice_sets.drop_duplicates(subset = ['section_id','path_nodes'], keep = 'first')

# check that observed trips are retained
assert (choice_sets['method'] == 'observed').sum() == choice_sets['section_id'].unique().shape[0]

choice_sets.shape

# resort by section id
choice_sets = choice_sets.sort_values(by = ['section_id', 'path_id'])

choice_sets['section_id'].unique().shape

choice_sets['path_id'].max()

trip_metrics = pd.read_csv("data/trip_metrics_{}_k_{}_no_PSL.csv".format(overall_method,k))

assert not np.any(trip_metrics.isna())

# Filter trip metrics to match the choice set
trip_metrics = choice_sets[['section_id', 'path_id']].merge(trip_metrics, on = ['section_id', 'path_id'], how = 'left')

assert not np.any(trip_metrics.isna())

trip_metrics.shape

# Remove sections with only one alternative

choice_set_sizes = choice_sets.groupby('section_id')['path_id'].count().reset_index()

choice_sets = choice_sets[choice_sets['section_id'].isin(choice_set_sizes[choice_set_sizes['path_id'] > 1]['section_id'])]
trip_metrics = trip_metrics[trip_metrics['section_id'].isin(choice_set_sizes[choice_set_sizes['path_id'] > 1]['section_id'])]

trip_metrics.shape

# check: choice set size should equal trip metrics size - both include observed trips now
assert choice_sets.shape[0]  == trip_metrics.shape[0]

# number NOT including the observed trip - add 1 for python indexing
num_alternatives = choice_sets['path_id'].max() + 1 # 31 + 1

# this takes about 20 minutes for a 20-member choice set at ~3000 trips
section_ids = []
path_ids = []
path_size_corrections_choice_set = []
path_size_corrections_observed = []
path_size_corrections_all = []
path_size_logit_all = []
for section_id, group in tqdm(choice_sets.groupby('section_id')):

    choice_set_gdf = calculate_path_membership(group, num_alternatives, lts_simple)
    
    # compute path size correction sum
    for j in range(choice_set_gdf.columns[-2] + 1): # iterate over choice set path columns
        path_gdf = choice_set_gdf[~choice_set_gdf[j].isna()]
        if len(path_gdf) == 0: # continue if alternative j is not present in choice set
            continue

        # each path should have at least one unique segment that is not in any other path?
        # maybe not if it overlaps multiple different paths but is still different
        #assert path_gdf['delta_al'].min() == 1
        
        path_size_correction = path_size_corr(path_gdf)
        path_size = path_size_logit(path_gdf)
        assert round(path_size,7) >= 0
        assert round(path_size,7) <= 1
        assert path_size_correction <= 0 # path size correction ranges from -infinity to 0
        path_size_corrections_all.append(path_size_correction) # the trip metrics are organized with the observed trip at the end of the set
        path_size_logit_all.append(round(path_size,7))
        section_ids.append(section_id)
        

len(path_size_corrections_all)

trip_metrics['path_size_logit'] = path_size_corrections_all
trip_metrics['path_size'] = path_size_logit_all
trip_metrics['section_id_copy'] = section_ids
#trip_metrics['path_id_copy'] = path_id

# make sure it lines up
assert np.all(trip_metrics['section_id'] == trip_metrics['section_id_copy'])

if filter_overlapping == True:
    fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}_{}_percent.csv".format(num_alternatives_save, 
                                                            overall_method, k, filter_overlapping,
                                                            int(similarity_threshold*100))
else:
    fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives_save, 
                                                            overall_method, k, filter_overlapping)

trip_metrics.drop(columns = 'section_id_copy').to_csv(fn, index = None)




