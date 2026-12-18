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

# # Doubly-stochastic choice set generation
#
# From Prato et al. 2018
#
# Define a cost function as a combination of parameters, then sample random weighting parameters and do repeated shortest-path searches. The labelling approach is a special case of this approach with fixed weights where the weight is 1 for the label in question and 0 for all others.
#
# Link cost $C_a$ used in Prato 2018:
#
# $$C_a = \beta_T T_a + \beta_D D_a + \sum_{k=1}^K (\beta_{P_k} P_{ak} D_a) 
#         +\sum_{h=1}^H (\beta_{S_h} S_{ah} D_a) + \beta_U U_a D_a 
#         + \beta_W W_a D_a + \epsilon_a $$
#
#
# - $T_a$ = travel time on link $a$
# - $D_a$ = length of link $a$
# - $P_{ak} = 1$ if link $a$ is of path type $k$ (i.e. cycle track, local road, etc)
# - $S_{ah} = 1$ if link $a$ has surface type $h$
# - $U_a = 1$ if link $a$ has scenic land use on right-hand side
# - $W_a = 1$ if link $a$ is wrong-way travel
# - $\epsilon_a = $ error term for link $a$
#
# $\beta$ values are drawn from random distributions to model heterogeneity in route preference. They used an iterative process to adjust distributions to get the highest coverage with observed routes. 
#
# For our purposes, will remove time (not separable from distance) and surface type, and add turns + signals:
#
# $$C_a =  \beta_D D_a + \sum_{k=1}^K (\beta_{P_k} P_{ak} D_a) 
#          + \beta_U U_a D_a + \sum_{h=1}^H ( \beta_{T_h} T_{ah}) 
#         + \beta_W W_a D_a + \epsilon_a $$
#
# where $T_{ah} = 1$ if link $a$ ends in turning movement $h$ (combination of turn and signal).
#
# - $T_a$ = travel time on link $a$
# - $D_a$ = length of link $a$
# - $P_{ak} = 1$ if link $a$ is of path type $k$ (i.e. cycle track, local road, etc)
# - $U_a = 1$ if link $a$ has scenic land use on right-hand side
# - $W_a = 1$ if link $a$ is wrong-way travel
# - $\epsilon_a = $ error term for link $a$
#
# Version without turns:
#
# $$C_a =  \beta_D D_a + \sum_{k=1}^K (\beta_{P_k} P_{ak} D_a) 
#         + \beta_W W_a D_a + \epsilon_a $$
#
# - $T_a$ = travel time on link $a$
# - $D_a$ = length of link $a$
# - $P_{ak} = 1$ if link $a$ is of path type $k$ (i.e. cycle track, local road, greenspace, etc)
# - $W_a = 1$ if link $a$ is wrong-way travel
# - $\epsilon_a = $ error term for link $a$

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
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

nodes_df = gpd.read_file("data/lts_cycling_2023_nodes_w_lts.geojson")

matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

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

# ## Calculate segment metrics for weighting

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

# make lts columns for weighting
lts[['lts1', 'lts2', 'lts3', 'lts4']] = pd.get_dummies(lts['lts']).astype('int')

# create parameters to use as weights in shortest path search
lts['length'] = lts.length # in metres
lts['lts_weighted_length'] = lts['length']*lts['lts']
lts['abs_grade'] = np.abs(lts['grade'])
lts['abs_elevation_change'] = np.abs(lts['elevation_change'])
lts['abs_elevation_change'] = lts['abs_elevation_change'].fillna(0) # at the corners there are some missing - set to 0
lts['unshaded_length'] = (1-lts['shade']) * lts['length']
lts['unshaded'] = 1 - lts['shade']
lts['any_greenspace'] = np.any(lts[greenspace_cols] == 1, axis = 1)

from functions import simplify_network

lts_simple = simplify_network(lts)

params = ['trail', 'cycle_track', 'bike_lane', 'any_infra', 'arterial', 'collector', 'local', 'any_greenspace', 'light', 
         'neighbourhood', 'MixedUse', 'employment', 'lts1', 'lts2', 'lts3', 'lts4']

for param in params:
    lts['{}_len'.format(param)] = np.abs(lts[param])*lts['length']
    lts['not_{}_len'.format(param)] = (1-np.abs(lts[param]))*lts['length']

# +
weights = ['lts_weighted_length', 'abs_elevation_change', 'unshaded_length', 'speed_length']

for param in params:
    weights.append('{}_len'.format(param))
    weights.append('not_{}_len'.format(param))
# -

oneway_code = {'Not One-Way': 0, 'Against-Digitization': -1.0, 'Follow-Digitization': 1.0}

# some of the dir codes are NA from added edges
lts['oneway_dir_code'] = lts['oneway_dir_code_desc'].map(oneway_code)

G = create_simplified_graph_from_network(lts, weights)

# ### Grade and wrong-way travel
#
# Both of these depend on the direction of travel.

# create a directed copy of the graph to use for wrong-way travel
G_dir = G.to_directed()

# for oneway travel
oneway_penalty = 0.05

# +
# add wrongway travel and grade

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

    # grade
    if np.all((row['to_intersection_id'] == tnode) & (row['from_intersection_id'] == fnode)):
        # follows direction of digitization
        G_dir[fnode][tnode]['grade'] = row['grade'].values[0]
    elif np.all((row['to_intersection_id'] == fnode) & (row['from_intersection_id'] == tnode)):
        # against direction of digitization
        G_dir[fnode][tnode]['grade'] = -row['grade'].values[0] # flip the sign of grade

    # make sure assignment happened
    assert 'grade' in G_dir[fnode][tnode]
    
    count += 1
# -

# for each directed edge, the edge in the opposite direction should have the opposite sign grade
for i, edge in tqdm(enumerate(G_dir.edges)):
    if np.isnan(G_dir[edge[1]][edge[0]]['grade']):
        continue
    assert G_dir[edge[0]][edge[1]]['grade'] == -G_dir[edge[1]][edge[0]]['grade']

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


# In Rasmussen et al 2016, they say they don't evaluate link costs for the entire graph each time, just doing it as the shortest-path tree is built. It is possible to supply a function for the weight in shortest path instead of a static edge attribute. From [networkx documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.simple_paths.shortest_simple_paths.html): "The function must accept exactly three positional arguments: the two endpoints of an edge and the dictionary of edge attributes for that edge. The function must return a number or None. The weight function can be used to hide edges by returning None."

# $$C_a =  \beta_D D_a + \sum_{k=1}^K (\beta_{P_k} P_{ak} D_a) 
#          + \beta_U U_a D_a + \sum_{h=1}^H ( \beta_{T_h} T_{ah}) 
#         + \beta_W W_a D_a + \epsilon_a $$
#

def link_cost_from_column(column_list, beta_list, edge, scale_factor=2):
    """
    Return a randomly sampled generalized edge cost based on a list of attributes (column_list)
    and their corresponding means and variances for a lognormal distribution.

    Calculate an aggregate link cost as a function of a variety of weight parameters.
    Based on the doubly stochastic method as used in Prato et al. 2018.
    In the paper they have a dummy variable for whether the link is of the type that each beta applies to,
    but since I've already calculated lengths for each variable, we can just use those lengths directly.
    """

    cost = 0
    for i, col in enumerate(column_list):
        edge_random_len = max(0, np.random.normal(edge[col], scale = edge[col]/scale_factor))
        cost += beta_list[i]*edge_random_len
    return cost


grade_bins = [-0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1]
mean_list_grade = [2, 1.25, 0.75, 0.5, 0.5, 1, 1.5, 2] # <-10, [-10, -5), [-5 to -2), [-2, 0), [0,2), [2, 5), [5, 10], >= 10
var_list_grade = [0.75, 0.5, 0.25, 0.25, 0.25, 0.25, 0.5, 0.75]


def link_cost_grade(grade_bins, beta_list, edge, scale_factor=2):
    """
    Return a link cost based on the edge grade and a random variable drawn from a lognormal with 
    means and variances given by mean_list and var_list
    """
    edge_random_len = max(0, np.random.normal(edge['length'], scale = edge['length']/scale_factor))
    if np.isnan(edge['grade']): # some grade info is missing because of the edge of the dataset
        # in this case, assume grade = 0
        middle = int(round(len(beta_list)/2))
        beta = beta_list[middle]
    elif edge['grade'] < grade_bins[0]:
        beta = beta_list[0]
    elif edge['grade'] >= grade_bins[-1]:
        beta = beta_list[-1]
    else:
        for i in range(len(grade_bins)-1):
            if grade_bins[i] <= edge['grade'] < grade_bins[i+1]:
                beta = beta_list[i+1]
    return beta*edge_random_len


mean_wrongway = 1.5
var_wrongway = 2.25 # high variance - personal variability

from functions import plot_matches, nodes_to_edges

# TURNS - complicated to work this into the same cost function. Perhaps do a separate turn-minimizing trip?
# It would be nice to include this along with other attributes. See what we get with this method and then reconsider?

# example for testing
section_id = "646c1d427293ea5d1718a43a"

matched_route = ast.literal_eval(matched_routes_df[matched_routes_df['section_id'] == section_id]['route'].values[0])
start_node, end_node = get_start_and_end_nodes(section_id, matched_routes_df, lts)

column_list = ['length', 'bike_lane_len', 'cycle_track_len', 'not_any_infra_len', 'trail_len',
              'arterial_len', 'collector_len', 'local_len',
              'any_greenspace_len', 'not_any_greenspace_len', 
              'lts1_len', 'lts2_len', 'lts3_len', 'lts4_len']

# I'm using the parameters from Prato et al. 2018 as a starting point and making reasonable assumptions for things they don't include. General idea is things we think are good should have a lower cost (lower mean).

# +
mean_list = [1, 0.75, 0.25, 1.5, 0.5, 
             0.75, 1, 2.5,
             0.25, 1.25, 0.75, 0.75, 1.25, 1.25]

var_list = [0.25, 0.5625, 0.25, 1.5625, 0.25, 
            0.5, 0.5, 0.75, 
            0.25, 0.5, 0.5, 0.5, 0.5, 0.5]


# -

def link_cost_wrongway(beta_wrongway, edge, scale_factor=2):
    if edge['oneway'] == 1: # wrong-way travel
        edge_random_len = max(0, np.random.normal(edge['length'], scale = edge['length']/scale_factor))
        return beta_wrongway*edge_random_len
    else:
        return 0


def full_link_cost(column_list, beta_list_column, grade_bins, beta_list_grade, 
                   beta_wrongway, edge, scale=1/2, min_length = 0.05):
    """
    Combined cost function in order to draw one edge random weight for each link
    """

    # randomize edge length
    edge_random_scale = np.random.normal(0, scale = scale)
    
    cost = 0
    # attributes
    for i, col in enumerate(column_list):
        edge_random_len = max(edge[col]*min_length, edge[col]*(1+edge_random_scale))
        cost += beta_list_column[i]*edge_random_len

    # grade
    edge_random_len =  max(edge['length']*min_length, edge['length']*(1+edge_random_scale))
    if np.isnan(edge['grade']): # some grade info is missing because of the edge of the dataset
        # in this case, assume grade = 0
        middle = int(round(len(beta_list_grade)/2))
        beta = beta_list_grade[middle]
    elif edge['grade'] < grade_bins[0]:
        beta = beta_list_grade[0]
    elif edge['grade'] >= grade_bins[-1]:
        beta = beta_list_grade[-1]
    else:
        for i in range(len(grade_bins)-1):
            if grade_bins[i] <= edge['grade'] < grade_bins[i+1]:
                beta = beta_list_grade[i+1]
    cost += beta*edge_random_len

    # wrongway
    if edge['oneway'] == 1: # wrong-way trave
        cost += beta_wrongway*edge_random_len

    return cost


k = 30

paths = []
for i in range(k):
    # draw random parameters for attributes
    beta_list_column = []
    for j in range(len(mean_list)):
        mean = mean_list[j]
        std = np.sqrt(var_list[j])
        beta = np.random.lognormal(mean, std)
        beta_list_column.append(beta)
    # for grade
    beta_list_grade = []
    for j in range(len(mean_list_grade)):
        mean = mean_list_grade[j]
        std = np.sqrt(var_list_grade[j])
        beta = np.random.lognormal(mean, std)
        beta_list_grade.append(beta)
    
    # for wrongway
    beta_wrongway = np.random.lognormal(mean_wrongway, var_wrongway)
    
    # solve shortest path
    path = nx.shortest_path(G_dir, source = start_node, target = end_node, 
               weight = lambda u, v, d: link_cost_from_column(column_list, beta_list_column, d) 
                                        + link_cost_grade(grade_bins, beta_list_grade, d)
                                        + link_cost_wrongway(beta_wrongway, d))
    #path = nx.shortest_path(G_dir, source = start_node, target = end_node, 
    #    weight = lambda u, v, d: full_link_cost(column_list, beta_list_column, grade_bins, 
    #                                            beta_list_grade, beta_wrongway, d))
                                        
    paths.append(path)

# Should we be using the same random edge parameter for each attribute in a draw? As it stands now, the edge random length is randomized separately for each attribute. This would maybe dull the effect of parameter changes? 
#
# No, I think not: there is a separate link error term for each attribute in the original formulation. 

# Error term: The idea of doubly-stochastic is to have both the link attributes and the beta values be random. The final error term captures the randomness in link attribute, and rearranging the original equation, its value for link $a$ should be $\sum_j (\beta_j + \epsilon_j)\epsilon_a$, where $j$ is an attribute index and $\epsilon_a$ is the random part of link $a$. So yes, it is multiplied by the sum of all the randomly-drawn beta values. How to parametrize this in a distribution? 
# Easiest to just include the error in the edge attribute value itself as in the original formulation.

# +
colours = np.concat([cm.Oranges(np.linspace(0.25,0.95,k))])

# matched and shortest route
matched_route = ast.literal_eval(matched_routes_df[matched_routes_df['section_id'] == section_id]['route'].values[0])
score = matched_routes_df[matched_routes_df['section_id'] == section_id]['score'].values[0]
ax = plot_matches(section_id, matched_route, score, data_gdf, lts, close=False, savefig=False, basemap = False,
                  buffer =1200)

for nodelist in paths:
    edges = nodes_to_edges(nodelist)
    path_gdfb = lts_simple[(lts_simple['edge1'].isin(edges)) |
    (lts_simple['edge2'].isin(edges))]  

    path_gdfb.plot(ax = ax, alpha = 0.5, color = colours[i], linewidth = 3.5)

plt.tight_layout()

plt.savefig("doubly_stochastic_{}.png".format(section_id), dpi = 300)
# -

# ### Run doubly stochastic generation for all trips

k = 140

# +
paths = []
path_ids = []
section_ids = []
betas_cols = []
betas_grade = []
betas_wrongway_list = []

for section_id, group in tqdm(data_gdf.groupby('section_id2')):
    
    #if count > 10: # do a small sample for testing
    #    break
    
    if matched_routes_df['section_id'].str.contains(section_id).sum() == 0: # if there is no matched route
        unmatched_count += 1
        continue

    path_id = 0

    matched_route = ast.literal_eval(matched_routes_df[matched_routes_df['section_id'] == section_id]['route'].values[0])
    start_node, end_node = get_start_and_end_nodes(section_id, matched_routes_df, lts)

    for i in range(k):
        # draw random parameters for attributes
        beta_list = []
        for j in range(len(mean_list)):
            mean = mean_list[j]
            std = np.sqrt(var_list[j])
            beta = np.random.lognormal(mean, std)
            beta_list.append(beta)
        # for grade
        beta_list_grade = []
        for j in range(len(mean_list_grade)):
            mean = mean_list_grade[j]
            std = np.sqrt(var_list_grade[j])
            beta = np.random.lognormal(mean, std)
            beta_list_grade.append(beta)
        
        # for wrongway
        beta_wrongway = np.random.lognormal(mean_wrongway, var_wrongway)
        
        # solve shortest path
        path = nx.shortest_path(G_dir, source = start_node, target = end_node, 
                   weight = lambda u, v, d: link_cost_from_column(column_list, beta_list, d) 
                                            + link_cost_grade(grade_bins, beta_list_grade, d)
                                            + link_cost_wrongway(beta_wrongway, d))
                                            
        paths.append([int(i) for i in path])
        path_ids.append(path_id)
        section_ids.append(section_id)
        betas_cols.append(beta_list)
        betas_grade.append(beta_list_grade)
        betas_wrongway_list.append(beta_wrongway)
        
        path_id += 1

    # add turn-minimizing trip
    path = shortest_path_turn_penalty(G_dir, start_node, end_node, weight="length", penalty=turn_penalty)
    nodelist = [int(i) for i in path]
    paths.append(nodelist)
    section_ids.append(section_id)
    path_ids.append(path_id)
    betas_cols.append(np.nan)
    betas_grade.append(np.nan)
    betas_wrongway_list.append(np.nan)

# +
ds_path_nodes = pd.DataFrame()
ds_path_nodes['section_id'] = section_ids
ds_path_nodes['path_id'] = path_ids
ds_path_nodes['path_nodes'] = paths
ds_path_nodes['beta_col'] = betas_cols
ds_path_nodes['beta_grade'] = betas_grade
ds_path_nodes['beta_wrongway'] = betas_wrongway_list

ds_path_nodes.to_csv("doubly_stochastic_path_nodes_k_{}.csv".format(k), index = None)
# -

# Expand beta columns

# +
ds_path_nodes_dropna = ds_path_nodes[['section_id', 'path_id', 'beta_col', 'beta_grade']].dropna()

ds_path_nodes_dropna[column_list] = pd.DataFrame(ds_path_nodes_dropna['beta_col'].tolist(), 
                                                 index = ds_path_nodes_dropna.index)

grade_cols = ['under_neg_10', 'neg_10_to_neg_5', 'neg_5_to_neg_2',
              'neg_2_to_0', '0_to_2', '2_to_5', '5_to_10', 'over_10']

ds_path_nodes_dropna[grade_cols] = pd.DataFrame(ds_path_nodes_dropna['beta_grade'].tolist(), 
                                                 index = ds_path_nodes_dropna.index)
# -

ds_path_nodes.merge(ds_path_nodes_dropna[['section_id', 'path_id'] + column_list + grade_cols],
                    on = ['section_id', 'path_id'], 
                    how = 'left').drop(columns = ['beta_col', 
                                'beta_grade']).to_csv("doubly_stochastic_path_nodes_k_{}.csv".format(k), index = None)


