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

# # Choice set generation
#
# - [x] Identify shortest path between trip start and end point
# - [ ] Generate shortest path alternatives
# - [ ] Check trip alternatives stats: do paths differ among parameters we care about? Are there any trips with not enough / no reasonable alternatives?
# - [ ] Save data in correct format

# Choice set alternatives:
# - stochastic, i.e. randomly generate link costs and do shortest path search
# - deterministic:
#     - path labelling: shortest path searches as a function of different attributes
#     - link penalty: keep the cost function the same, but increase the cost of links used in the current route, then redo shortest path
#     - link elimination: eliminate a link used in the current path, then redo shortest path search.
# - Try the breadth-first link elimination method? BFS-LE
#
# Methods to try:
# - [x] labeling, generating n (usually n=1) unique routes for each type of label
# - [x] stochastic based on shortest path?
# - [ ] BFS-LE
#
# This stochastic shortest path search is similar to the "Monte Carlo repeated shortest path search was adopted with distance as criterion where link distances were repeatedly randomized using a normal distribution with stepwise increasing variance until no new routes are generated after a given number of iterations." Bovy, 2009,
#
# It is the same as that done in Rieser-Schüssler et al, 2013

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point
from tqdm import tqdm
from itertools import islice
import random, ast, os, math
import matplotlib.cm as cm
from pyogrio import read_dataframe # faster than geopandas

from functions import create_simplified_graph_from_network, get_start_and_end_nodes

# +
# output of network_data.py
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

# output of network_data.py
nodes_df = gpd.read_file("data/lts_cycling_2023_nodes_w_lts.geojson")

# output of map matching
matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

# load trip geodataframe
try:
    data_gdf = gpd.read_file("data/trips_bike_score_filtered.geojson")
except:
    data1 = pd.read_csv("data/traces_bike_filtered_no_errors.csv") # error-free data
    data2 = pd.read_csv("data/traces_bike_filtered_trimmed.csv")
    #unfiltered_sample = pd.read_csv("sample_traces_unfiltered.csv") # a random selection of 100 trips
    trips_bike_filtered = pd.read_csv("data/trips_bike_filtered.csv")
    toronto_sections = trips_bike_filtered[(trips_bike_filtered['start_city'] == 'Toronto') 
        & (trips_bike_filtered['end_city'] == 'Toronto')]['section_id']
    data1['section_id2'] = data1['section_id']
    
    data = pd.concat([data1, data2])
    
    data = data[data['section_id'].isin(toronto_sections)]
    
    # make geodataframe with lat-long columns
    data_gdf = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data['longitude'], 
                                                                            data['latitude']),
                                 crs="EPSG:4326")
    
    utm_crs = data_gdf.estimate_utm_crs()
    
    data_gdf = data_gdf.to_crs(utm_crs)
    
    data_gdf = data_gdf.sort_values(by = ['trip_id', 'section_id2', 'fmt_time'])
    
    data_gdf['section_id2'].unique().shape
    
    # filter trips with a lower map match score than this
    score_threshold = 0.001
    
    matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")
    keep_sections = matched_routes_df[matched_routes_df['score'] >= score_threshold]['section_id']
    
    # 4% of matches removed for being below the score threshold
    print((matched_routes_df.shape[0] - keep_sections.shape[0]) / matched_routes_df.shape[0])
    
    # post-filter to Toronto trips - map matching was done on some trips that end outside Toronto
    matched_routes_df = matched_routes_df[matched_routes_df['section_id'].isin(data_gdf['section_id2'])]
    
    print("Of {} traces, {} ({}%) were successfully map matched.".format(data_gdf['section_id2'].unique().shape[0],
                                            matched_routes_df.shape[0], 
                                            matched_routes_df.shape[0] * 100 / data_gdf['section_id2'].unique().shape[0]))
    
    data_gdf = data_gdf[data_gdf['section_id2'].isin(keep_sections)]
    print(data_gdf.shape[0])

    data_gdf.to_file("data/trips_bike_score_filtered.geojson", index = None)

print(data_gdf['section_id2'].unique().shape)

# ## Calculate segment metrics for weighting

from functions import wrong_way_travel

# includes Parks and Natural areas from the land use dataset
greenspace_cols = ['Parks', 'Natural areas', 'Cemetery', 'Park', 'Golf Course',
       'Hydro Field/Utility Corridor', 'Building Grounds', 'Open Green Space',
       'Orphaned Space', 'Civic Centre Square', 'Boulevard', 'Traffic Island',
       'Cul de Sac']

trail = ['Multi-Use Trail', 'Multi-Use Trail - Entrance', 'Multi-Use Trail - Boulevard', 'Multi-Use Trail - Existing Connector',
          'Multi-Use Trail - Existing Connector']
cycle_track = ['Cycle Track', 'Bi-Directional Cycle Track', 'Cycle Track - Contraflow']
bike_lane = ['Bike Lane', 'Bike Lane - Contraflow', 'Bike Lane - Buffered']

feature_code_desc = pd.read_csv("data/network_components/feature_code_desc.csv")

lts = lts.merge(feature_code_desc, on = 'feature_code', how = 'left')

# create final speed column by updating Bo's speed with new speed limit and fill nas with 0
lts['final_speed'] = lts['Final_Spee'].fillna(lts['speed_limit'])
lts['final_speed'] = lts['final_speed'].fillna(0)

# +
lts['trail'] = (lts['INFRA_HIGH'].isin(trail) | (lts['feature_code_desc'].isin(['Trail', 'Walkway']))).astype('int')
lts['cycle_track'] = (lts['INFRA_HIGH'].isin(cycle_track)).astype('int')
lts['bike_lane'] =  (lts['INFRA_HIGH'].isin(bike_lane)).astype('int')
lts['any_infra'] = (lts['INFRA_HIGH'].isin(trail + cycle_track + bike_lane) | (lts['feature_code_desc'].isin(['Trail', 'Walkway']))).astype('int')

lts['arterial'] = (lts['feature_code_desc'].isin(['Minor Arterial', 
                                                               'Major Arterial',
                                                               'Major Arterial Ramp',
                                                               'Minor Arterial Ramp'])).astype('int')


lts['collector'] = (lts['feature_code_desc'] == 'Collector').astype('int')
lts['local'] = (lts['feature_code_desc'].isin(['Local', 'Laneway',
                                                                'Pending', 'Other',
                                                                 'Access Road'])).astype('int')

lts['neighbourhood'] = ((lts['Neighbourhoods'] == 1)
                                 | (lts['ApartmentNeighbourhoods'] == 1)).astype('int')

lts['employment'] = ((lts['GeneralEmployment'] == 1)
                                 | (lts['CoreEmploymentAreas'] == 1)).astype('int')

# speed-weighted length
lts['speed_length'] = lts['final_speed']*lts['length']
# -

# create parameters to use as weights in shortest path search
lts['length'] = lts.length # in metres
lts['lts_weighted_length'] = lts['length']*lts['lts']
lts['abs_grade'] = np.abs(lts['grade'])
lts['abs_elevation_change'] = np.abs(lts['elevation_change'])
lts['abs_elevation_change'] = lts['abs_elevation_change'].fillna(0) # at the corners there are some missing - set to 0
lts['unshaded_length'] = (1-lts['shade']) * lts['length']
lts['unshaded'] = 1 - lts['shade']
lts['any_greenspace'] = np.any(lts[greenspace_cols] == 1, axis = 1)

params = ['trail', 'cycle_track', 'bike_lane', 'any_infra', 'arterial', 'collector', 'local', 'any_greenspace', 'light', 
         'neighbourhood', 'MixedUse', 'employment']

# how much to penalize each factor: if oneway_penalty == 0, then the weights are fully on or off, 
# e.g. if oneway_penalty == 0, then a local road segment has weight == length and a non-local road segment has weight == 0.
# if oneway_penalty == 0.5, then there is no category distinction, the segment length is split equally between have and have-not. 
# this should range between 0 and 0.5. 0.5 = no category difference, 0 = strongest difference
oneway_penalty = 0.05

for param in params:
    lts['{}_len'.format(param)] = np.abs(lts[param]-oneway_penalty)*lts['length']
    lts['not_{}_len'.format(param)] = (1-np.abs(lts[param]-oneway_penalty))*lts['length']

# +
weights = ['lts_weighted_length', 'abs_elevation_change', 'unshaded_length', 'speed_length']

for param in params:
    weights.append( '{}_len'.format(param))
    weights.append('not_{}_len'.format(param))
# -

oneway_code = {'Not One-Way': 0, 'Against-Digitization': -1.0, 'Follow-Digitization': 1.0}

# some of the dir codes are NA from added edges
lts['oneway_dir_code'] = lts['oneway_dir_code_desc'].map(oneway_code)

G = create_simplified_graph_from_network(lts, weights)

# **Wrong-way travel**

# create a directed copy of the graph to use for wrong-way travel
G_dir = G.to_directed()

count = 0
for edge in tqdm(G_dir.edges(data=True)):
    #if count > 3000:
    #    break
    oneway = -1 # default
    fnode = edge[0]
    tnode = edge[1]
    row = lts[lts['centreline_id'] == edge[2]['name']]

    if np.any((row['oneway_dir_code'] == 0) | (row['INFRA_HIGH'].isin(['Bike Lane - Contraflow', 'Cycle Track - Contraflow', 'Bi-Directional Cycle Track']))):
        oneway = 0 # travel allowed in this direction
    
    elif np.all((row['to_intersection_id'] == tnode) & (row['from_intersection_id'] == fnode)):
        # follows direction of digitization
        if (row['oneway_dir_code'] == 1).values[0]:
            oneway = 0 # travel allowed in this direction
        elif (row['oneway_dir_code'] == -1).values[0]:
            oneway = 1 # travel NOT allowed in this direction
            
    elif np.all((row['to_intersection_id'] == fnode) & (row['from_intersection_id'] == tnode)):
        # against direction of digitization
        if (row['oneway_dir_code'] == -1).values[0]:
            oneway = 0 # travel allowed in this direction
        elif (row['oneway_dir_code'] == 1).values[0]:
            oneway = 1 # travel NOT allowed in this direction

    # make sure assignment happened
    assert oneway in [0,1] 
    
    G_dir[fnode][tnode]['oneway'] = oneway
    G_dir[fnode][tnode]['oneway_weight'] = np.abs(oneway-oneway_penalty) # weight is smaller if in the right direction of travel (oneway = 0)
    
    count += 1

# ### Add bearing and coordinates for turn penalty

from shortest_path_turn_penalty.shortest_path_turn_penalty import shortest_path_turn_penalty
from shortest_path_turn_penalty.shortest_path_util import penalty_turns

from functions import calculate_bearing

for node in tqdm(G_dir.nodes):
    G_dir.nodes[node]['x'] = nodes_df[nodes_df['node_id'] == node]['geometry'].x.values[0]
    G_dir.nodes[node]['y'] = nodes_df[nodes_df['node_id'] == node]['geometry'].y.values[0]

# Add bearing attribute to graph edges

for edge in tqdm(G_dir.edges):
    G_dir[edge[0]][edge[1]]['bearing'] = calculate_bearing(G_dir, edge[0], edge[1])

# this penalty is in units of whatever the weight used for shortest path search is
# so if using length, it's in metres
left_turn_penalty = 400
right_turn_penalty = left_turn_penalty/2

# calculate turn penalty for pairs of edges if there is a turn
# the cost is in units of the weight and is added if incurred
# for the examples I tried, these costs resulted in a genuine least-turns path
turn_penalty = penalty_turns(G_dir, left_turn_penalty=left_turn_penalty, right_turn_penalty=right_turn_penalty)

# ## Labeling method
#
# - [x] shortest path
# - [x] shortest LTS-weighted path
# - [x] grade-minimizing path - use absolute elevation change in order to account for segment lengths
# - [x] turn-minimizing path (tricky)
# - [ ] stop-light-minimizing path
# - [x] path with fewest straight or left-turns over high-stress segments (tricky)
#       - we have intersection lts and segment lts, and intersection control
# - [x] green space maximizing path (2/3 of segments are marked as green space adjacent so this is often shortest path)
# - [x] shade maximizing path (or unshaded-minimizing path) - may be a short path if alternate shady paths don't exist

# add shortest path to weights
weights = ['length'] + weights

from functions import nodes_to_edges

# ### Calculate choice set routes - path labelling method

# +
paths = []
weights_used = []
path_ids = []
section_ids = []

for section_id, group in tqdm(data_gdf.groupby('section_id2')):

    if matched_routes_df['section_id'].str.contains(section_id).sum() == 0: # if there is no matched route
        unmatched_count += 1
        continue

    path_id = 0

    start_node, end_node = get_start_and_end_nodes(section_id, matched_routes_df, lts)

    for weight in weights:
        #print(weight)
        k_list = nx.shortest_path(G, source = start_node, target = end_node, weight = weight)
        nodelist = [int(i) for i in k_list] # save as int
        paths.append(nodelist)
        weights_used.append(weight)
        section_ids.append(section_id)
        path_ids.append(path_id)

        path_id += 1

    # wrongway travel
    k_list = nx.shortest_path(G_dir, source = start_node, target = end_node, weight = 'oneway_weight')
    nodelist = [int(i) for i in k_list] 
    paths.append(nodelist)
    weights_used.append('oneway_weight')
    section_ids.append(section_id)
    path_ids.append(path_id)
    path_id += 1

    # turn-minimizing
    path = shortest_path_turn_penalty(G_dir, start_node, end_node, weight="length", penalty=turn_penalty)
    nodelist = [int(i) for i in path]
    paths.append(nodelist)
    weights_used.append('turn_minimizing')
    section_ids.append(section_id)
    path_ids.append(path_id)

    path_id += 1

# +
deterministic_path_nodes = pd.DataFrame()
deterministic_path_nodes['section_id'] = section_ids
deterministic_path_nodes['path_id'] = path_ids
deterministic_path_nodes['method'] = weights_used
deterministic_path_nodes['path_nodes'] = paths

deterministic_path_nodes.to_csv("deterministic_path_nodes.csv", index = None)
