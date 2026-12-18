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

# This code was formerly in calculate_trip_metrics.ipynb, but after combining the observed trip with the choice set, I am moving the separate observed trip code here.

import pandas as pd
import numpy as np
import ast, glob
import geopandas as gpd
from tqdm import tqdm
from matplotlib import pyplot as plt
from itertools import groupby

from functions import (create_simplified_graph_from_network, get_start_and_end_nodes, 
                        edges_to_nodes, nodes_to_edges, calculate_metrics, process_trip_metrics,
                        simplify_network, process_trip_metrics)

# ## Load data

matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

# +
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

# set code to 0 for not one way - was sometimes NaN
lts.loc[lts['oneway_dir_code_desc'] == 'Not One-Way', 'oneway_dir_code'] = 0

nodes_df = gpd.read_file("data/lts_cycling_2023_nodes_w_lts.geojson")
nodes_df['y'] = nodes_df.geometry.y
nodes_df['x'] = nodes_df.geometry.x

# ## Process network file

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

lts_simple = simplify_network(lts)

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

# ## Calculate trip metrics

from functions import path_grade_and_wrongway, deduplicate

# Process matched routes to get list of nodes and trimmed routes

# +
# get node list for list of centreline edges
matched_routes_df['route_list'] = matched_routes_df['route'].apply(lambda x: ast.literal_eval(x))
nodes = matched_routes_df['section_id'].apply(lambda x: get_start_and_end_nodes(x, matched_routes_df, lts))
matched_routes_df[['start_node', 'end_node']] = nodes.to_list()

# the edges to nodes function also trims repeated last edges
matched_routes_df['path_nodes1'] = matched_routes_df.apply(lambda x: 
                                    edges_to_nodes(x['route_list'], x['start_node'], x['end_node'], lts), 
                                    axis = 1)
matched_routes_df['path_nodes'] = matched_routes_df['path_nodes1'].apply(lambda x: [int(i) for i in x])

# if last edge is repeated, trim it, preserving edge order otherwise
matched_routes_df['route_list_trimmed'] = matched_routes_df['route_list'].apply(
        lambda x: x[:-2] + deduplicate(x[-2:]))
# -

df = []
assertion_error_ids = []
for i, row in tqdm(matched_routes_df.iterrows()):
    section_id = row['section_id']
    # this is a list of centreline IDs returned by the matching algorithm, with final repeating edges removed
    matched_route = row['route_list_trimmed']
    path_nodes = row['path_nodes']

    start_node = path_nodes[0]
    end_node = path_nodes[-1]
        
    # sometimes the same segment is repeated in a route. 
    # to capture it in metrics, select edges the number of times they appear in the route
    # this is not an issue for shortest-path based choice sets because they don't have any loops
    orig_indexes = lts.reset_index().set_index('centreline_id').loc[matched_route, 'index']
    # select edges in order to make path gdf
    path_gdf = lts.loc[orig_indexes]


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
               'path_id':0,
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
               'method':'observed'
               })
    # add lts lengths
    df[-1].update(dict(zip(lts_length.index, lts_length.values)))
    

len(assertion_error_ids) # this should be small - only for observed trips with a parallel edge somewhere

# fill missing lts values with 0
trip_metrics = process_trip_metrics(df)

# save before path size correction computation
trip_metrics.to_csv("data/trip_metrics_matched_routes.csv", index = None)

# ### Turns - matched routes

from functions import summarize_turns

# TURNS - ~cut down from 30 mins to 2:30 for matched trips
turns_df_list = []
turns_df_summary = []
for i, row in tqdm(matched_routes_df.iterrows()):
    section_id = row['section_id']
    # this is a list of centreline IDs returned by the matching algorithm, with final repeating edges removed
    matched_route = row['route_list_trimmed']
    path_nodes = row['path_nodes']
    path_id = 0

    start_node = path_nodes[0]
    end_node = path_nodes[-1]

    # use lts simple to avoid parallel edges
    turns_df = calculate_turns_from_nodes(path_nodes, nodes_df, lts_simple, turn_types, G, 
                                            node2lts, node2ltsmessage, node2sig, node2osm, edge2lts)
    turns_df['section_id'] = section_id

    # set turn to 'none' if only two segments intersecting and no traffic control
    turns_df.loc[(turns_df['turn_dir'].isin(['left', 'right'])) 
                & (turns_df['num_intersecting_edges'] == 2)
                & (turns_df['signal_type'] == 'none'), 'turn_dir'] = 'none'
    
    turns_df_list.append(turns_df)

    summary_df = summarize_turns(turns_df)
    summary_df['path_id'] = path_id
    # calculate summary stats
    turns_df_summary.append(summary_df)


turns_df = pd.concat(turns_df_list)

turns_df.to_csv("data/matched_trip_turn_statistics.csv", index = None)

pd.concat(turns_df_summary).to_csv("data/matched_trip_turn_summary.csv", index = None)

# ## Shortest paths

# Generate shortest paths

import networkx as nx

# +
unmatched_count = 0

shortest_paths = []
method = []
section_ids = []

count = 0

for i, row in tqdm(matched_routes_df.iterrows()):
    section_id = row['section_id']
    # this is a list of centreline IDs returned by the matching algorithm, with final repeating edges removed
    path_nodes = row['path_nodes']

    start_node = path_nodes[0]
    end_node = path_nodes[-1]

    # get shortest path
    try:
        shortest = nx.shortest_path(G, source = start_node, target = end_node, weight = 'length')
    except nx.NetworkXNoPath:
        print("No path found, {}".format(section_id))

    shortest_paths.append(np.array(shortest).astype('int').tolist())
        
    method += ["shortest"]

    section_ids += [section_id]

    count += 1
    

# +
shortest_path_nodes = pd.DataFrame()
shortest_path_nodes['section_id'] = section_ids
shortest_path_nodes['method'] = method
shortest_path_nodes['path_id'] = 0
shortest_path_nodes['path_nodes'] = shortest_paths

shortest_path_nodes.to_csv("shortest_path_nodes.csv", index = None)
# -

#map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")
shortest_path_nodes = pd.read_csv("shortest_path_nodes.csv")

# Use lts_simple for this, otherwise the mapping from edge to centreline ID is not many to 1, it is potentially many to many.
edges_to_centreline = pd.concat([lts_simple[['edge1', 'centreline_id']].rename(columns = {'edge1':'edge'}),
      lts_simple[['edge2', 'centreline_id']].rename(columns = {'edge2':'edge'})]).drop_duplicates()

# +
df = []

for i, row in tqdm(shortest_path_nodes.iterrows()):
    section_id = row['section_id']
    path_nodes = eval(row['path_nodes'])

    start_node = path_nodes[0]
    end_node = path_nodes[-1]

    edges = nodes_to_edges(path_nodes)
    # get list of centreline ids in order of path
    centreline_edges = edges_to_centreline.reset_index().set_index('edge').loc[edges, 'centreline_id'].values
        
    # get indices of centreline edges 
    orig_indexes = lts.reset_index().set_index('centreline_id').loc[centreline_edges, 'index']
    # select edges in order to make path gdf
    path_gdf = lts.loc[orig_indexes]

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
               'path_id':0,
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
               'method':'observed'
               })
    # add lts lengths
    df[-1].update(dict(zip(lts_length.index, lts_length.values)))
    
# -

# fill missing lts values with 0
trip_metrics_shortest = process_trip_metrics(df)

# save before path size correction computation
trip_metrics_shortest.to_csv("data/trip_metrics_shortest_paths.csv", index = None)

# #### Turns - shortest paths

turns_df_list = []
turns_df_summary = []
for i, row in tqdm(shortest_path_nodes.iterrows()):
    section_id = row['section_id']
    # this is a list of centreline IDs returned by the matching algorithm, with final repeating edges removed
    path_nodes = eval(row['path_nodes'])
    path_id = 0

    start_node = path_nodes[0]
    end_node = path_nodes[-1]

    # use lts simple to avoid parallel edges
    turns_df = calculate_turns_from_nodes(path_nodes, nodes_df, lts_simple, turn_types, G, 
                                            node2lts, node2ltsmessage, node2sig, node2osm, edge2lts)
    turns_df['section_id'] = section_id

    # set turn to 'none' if only two segments intersecting and no traffic control
    turns_df.loc[(turns_df['turn_dir'].isin(['left', 'right'])) 
                & (turns_df['num_intersecting_edges'] == 2)
                & (turns_df['signal_type'] == 'none'), 'turn_dir'] = 'none'
    
    turns_df_list.append(turns_df)

    summary_df = summarize_turns(turns_df)
    summary_df['path_id'] = path_id
    # calculate summary stats
    turns_df_summary.append(summary_df)


turns_df = pd.concat(turns_df_list)

turns_df.to_csv("data/shortest_path_turn_statistics.csv", index = None)

pd.concat(turns_df_summary).to_csv("data/shortest_path_turn_summary.csv", index = None)
