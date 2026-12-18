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

# ## Map matching stats
#
# - use most recent map matches (matched_routes_all_data_GPS_errors_filtered.csv) and calculate detour stats
#     - [x] get start and end points for each trimmed section
#     - [x] convert LTS network to graph
#     - [x] calculate shortest path
#     - [x] compare length to map matched length
#     - [x] might need to do something like start at the first intersection to fix start and end issues? Could either find the closest node to the start and end points, OR just use the start and end points of the map-matched route?
#
# Stats:
# - [x] Detour rate distribution
# - [x] Route lengths and shortest route lengths
# - [x] Average LTS of matched route and shortest route
# - [ ] Generate k shortest paths and check stats
#
# Note: use shortest_simple_paths to get k shortest paths: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.simple_paths.shortest_simple_paths.html#networkx.algorithms.simple_paths.shortest_simple_paths

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point
from tqdm import tqdm
import ast

from functions import plot_matches

# ## Load data

# +
# result of network_data.py
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

# result of map matching
matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

try:
    data_gdf = gpd.read_file("data/trips_bike_score_filtered.geojson")
    print("loading trip data")
except:
    print("loading and collating trip data")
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

from functions import create_simplified_graph_from_network, get_start_and_end_nodes, deduplicate

G = create_simplified_graph_from_network(lts, weights = ['length'])

# create both directions of edge to go from graph to map
lts['edge1'] = list(zip(lts['from_intersection_id'], lts['to_intersection_id']))
lts['edge2'] = list(zip(lts['to_intersection_id'], lts['from_intersection_id']))

# FIXME problem: there is an issue where sometimes including both directions of an edge means that two different edges are selected as part of the shortest route that are not actually supposed to be there. Need to go to the graph and check which one is shortest in these cases. 
#
# Solution: Define a sub-graph that is just the shortest edge between two nodes if there are parallel edges and use this for shortest path calculation.
#
# - [x] Developed a way to select the shortest path for plotting (see below)
# - [x] Continue to diagnose if this is tripping up networkx as well - why don't the lengths match between the fixed and networkx result? (Fixed: remove longer parallel edges)

# deduplicate repeated last segments
matched_routes_df['route_list'] = matched_routes_df['route'].apply(lambda x: ast.literal_eval(x))
# if last edge is repeated, trim it, preserving edge order otherwise
matched_routes_df['route_list_trimmed'] = matched_routes_df['route_list'].apply(
        lambda x: x[:-2] + deduplicate(x[-2:]))

# +
# loop through trips

matched_lengths = []
section_ids = []
shortest_lengths = []
lts_lengths_shortest = []
lts_lengths_matched = []
start_node_list = []
end_node_list = []
shortest_edge_list = []

unmatched_start_end = []

#for i, row in matched_routes_df.iterrows():
#    section_id = row['section_id']
#    group = data_gdf[data_gdf['section_id2'] == section_id]

unmatched_count = 0
for section_id, group in tqdm(data_gdf.groupby('section_id2')):
    if matched_routes_df['section_id'].str.contains(section_id).sum() == 0: # if there is no matched route
        unmatched_count += 1
        continue
        
    start_node, end_node = get_start_and_end_nodes(section_id, matched_routes_df, lts) # this trims double-back edges
    
    matched_route = matched_routes_df[matched_routes_df['section_id'] == section_id]['route_list_trimmed'].values[0]
    
    if start_node == 0 or end_node == 0:
        print("ambiguous start and end node: {}".format(section_id))
        unmatched_start_end.append(section_id)
        continue

    matched_length = lts[lts['centreline_id'].isin(matched_route)].length.sum()

    # can probably do this bit without a loop
    lts_length_matched = np.zeros(4)
    for j, row in lts[lts['centreline_id'].isin(matched_route)].iterrows():
        lts_length_matched[int(row['lts'] -1)] += row['geometry'].length
    
    score = matched_routes_df[matched_routes_df['section_id'] == section_id]['score'].values[0]
    
    shortest = nx.shortest_path(G, source = start_node, target = end_node, weight = 'length')
    shortest = np.array(shortest).astype('int').tolist() # convert to regular python ints instead of np int64
    
    shortest_length = nx.shortest_path_length(G, source = start_node, target = end_node, weight = 'length')

    # get lts lengths of paths and matches
    edges = []
    lts_length_shortest = np.zeros(4)
    for j in range(len(shortest)-1):
        edge = (shortest[j], shortest[j+1])
        edges.append(edge)
        
        lts_length_shortest[int(G.edges[edge]['LTS'] -1)] += G.edges[edge]['length']

    lts_lengths_shortest.append(lts_length_shortest)
    lts_lengths_matched.append(lts_length_matched)
    shortest_lengths.append(shortest_length)
    matched_lengths.append(matched_length)
    section_ids.append(section_id)
    start_node_list.append(start_node)
    end_node_list.append(end_node)
    shortest_edge_list.append(edges)
    
# -

# NEXT:
# - [x] compare shortest path lengths and matched path lengths - what is the detour average rate and distribution?
# - [x] compare lts breakdown of shortest path and matched paths
# - [x] calculate lts-weighted distance of shortest and matched paths
# - [x] Fix matching / plotting issue where sometimes too many edges are included

df = pd.DataFrame()
df['section_id2'] = section_ids
df['shortest_path_length'] = shortest_lengths
df['matched_path_length'] = matched_lengths
df['start_node'] = start_node_list
df['end_node'] = end_node_list
df['shortest_path_edges'] = shortest_edge_list
for i in range(1,5):
    df['shortest_path_lts{}'.format(i)] = np.array(lts_lengths_shortest)[:,i-1]
    df['matched_path_lts{}'.format(i)] = np.array(lts_lengths_matched)[:,i-1]

# +
df['shortest_path_length_lts_weighted'] = (df['shortest_path_lts1']*1 
                                           + df['shortest_path_lts2']*2 
                                           + df['shortest_path_lts3']*3 
                                           + df['shortest_path_lts4']*4) 

df['matched_path_length_lts_weighted'] = (df['matched_path_lts1']*1 
                                          + df['matched_path_lts2']*2 
                                          + df['matched_path_lts3']*3 
                                          + df['matched_path_lts4']*4)
# -

# check that the lengths match
assert np.all(np.isclose(df[['shortest_path_lts1', 'shortest_path_lts2', 'shortest_path_lts3', 'shortest_path_lts4']].sum(axis = 1),df['shortest_path_length']))
assert np.all(np.isclose(df[['matched_path_lts1', 'matched_path_lts2', 'matched_path_lts3', 'matched_path_lts4']].sum(axis = 1),df['matched_path_length']))

# Check cases where the shortest path is longer than the matched path. This is now fixed.

assert np.all(np.logical_or(np.array(df['matched_path_length'] >= df['shortest_path_length']), np.isclose(df['matched_path_length'], 
                                                                                                   df['shortest_path_length'])))

df['low_stress_shortest'] = df[['shortest_path_lts1', 'shortest_path_lts2']].sum(axis = 1)
df['low_stress_matched'] = df[['matched_path_lts1', 'matched_path_lts2']].sum(axis = 1)

df['fraction_low_stress_shortest'] = df['low_stress_shortest'] / df['shortest_path_length']
df['fraction_low_stress_matched']  = df['low_stress_matched'] / df['matched_path_length']

df.to_csv("map_match_stats_2023_centreline.csv", index = None)

# ## Investigate map matches

map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")

map_match_stats['detour_ratio'] = map_match_stats['matched_path_length'] / map_match_stats['shortest_path_length']

np.quantile(map_match_stats['detour_ratio'], np.arange(0,1.09, 0.1))

(map_match_stats['detour_ratio'] < 1.01).sum()

map_match_stats.shape

# So 30% of trips are the same length as the shortest path

# +
fig, axs = plt.subplots(1,3, figsize = (11,3.5))

axs[0].scatter(map_match_stats['shortest_path_length']/1000, map_match_stats['matched_path_length']/1000, s = 10, alpha = 0.2)

axs[0].plot([0, 50], [0, 50], 'k--', label = r'$y=x$')
axs[0].plot(np.array([0, 50]), np.array([0, 50])*1.5, 'k:', label = r'$y=1.5x$ (Circuitous routes)')

axs[1].scatter(map_match_stats['shortest_path_length']/1000, 
               map_match_stats['matched_path_length']/map_match_stats['shortest_path_length'], s = 10, alpha = 0.2)


axs[2].hist(map_match_stats['shortest_path_length']/1000, bins = np.arange(0, 20, 0.5), alpha = 0.5, label = "Shortest routes")
axs[2].hist(map_match_stats['matched_path_length']/1000, bins = np.arange(0, 20, 0.5), alpha = 0.5, label = "Observed routes")

axs[0].set_xscale('log')
axs[0].set_yscale('log')

axs[0].set_xlim(0.1, 40)
axs[0].set_ylim(0.1, 40)

axs[0].set_xlabel("Shortest route length (km)")
axs[0].set_ylabel("Observed route length (km)")

axs[1].set_xlabel("Shortest route length (km)")
axs[1].set_ylabel("Observed route length / \n shortest route length")

axs[1].set_yscale('log')

axs[0].legend()
axs[2].legend()

axs[2].set_ylabel("Number of trips")
axs[2].set_xlabel("Trip length (km)")

plt.tight_layout()

plt.savefig("matched_trip_path_length_comparison.png", dpi = 250)

# +
fig, ax = plt.subplots( figsize = (6,3.5))

ax.hist(map_match_stats['shortest_path_length']/1000, bins = np.arange(0, 20, 0.3), alpha = 0.5, label = "Shortest routes")
ax.hist(map_match_stats['matched_path_length']/1000, bins = np.arange(0, 20, 0.3), alpha = 0.5, label = "Observed routes")

ax.axvline(0.3, color = 'k', linestyle = '--', label = "Threshold for short trips removed")

ax.set_yscale('log')
ax.legend()

ax.set_ylabel("Number of trips")
ax.set_xlabel("Trip length (km)")

plt.tight_layout()

plt.savefig("length_distribution.png", dpi = 250)
# -

# ### Compare LTS for shortest and matched paths

import shapely

# get lts lengths of paths and matches
edges = []
for j in range(len(shortest)-1):
    edge = (shortest[j], shortest[j+1])
    edges.append(edge)

lts.columns

# Matched routes are more likely to be low stress than shortest routes:

# +
fig, axs = plt.subplots(1,2, figsize = (9,4))

axs[0].hist(df['fraction_low_stress_matched'], alpha = 0.5, label = "Matched route")
axs[0].hist(df['fraction_low_stress_shortest'], alpha = 0.5, label = "Shortest route")

axs[0].set_xlabel("Fraction of route that is lts 1 or 2")

axs[0].set_ylabel("Number of trips")

axs[0].legend()


axs[1].scatter(df['fraction_low_stress_matched'], df['fraction_low_stress_shortest'], alpha = 0.2)

axs[1].set_xlabel("Low stress fraction for matched routes")
axs[1].set_ylabel("Low stress fraction for shortest routes")


plt.tight_layout()

plt.savefig("low_stress_distribution_shortest_paths.png", dpi = 300)
# -

# We expect the LTS-weighted distance of the matched path to be shorter than the shortest path if people are detouring to avoid high lts. Or maybe the matched and shortest path lengths become more comparable.
#
# Matched routes are always the same length or longer than the shortest route, but when we weight by LTS, they become much more comparable. In the middle plot, the LTS-weighted routes are pulled below the line somewhat: sometimes the matched route appears shorter by LTS-weighting than the shortest path.
#

# +
fig, axs = plt.subplots(1,3, figsize = (11,4))

axs[0].scatter(df['shortest_path_length']/1000, df['matched_path_length']/1000, alpha = 0.2)
axs[0].set_ylabel("Matched route length (km)")
axs[0].set_xlabel("Shortest route length (km)")
axs[0].plot([0,800], [0,800], color = 'k', linestyle = '--', label = r'$y=x$')


axs[0].set_xscale('log')
axs[0].set_yscale('log')

axs[0].set_xlim(0.1, 8*10**1)
axs[0].set_ylim(0.1, 8*10**1)
axs[0].legend()


axs[1].scatter(df['shortest_path_length_lts_weighted']/1000, df['matched_path_length_lts_weighted']/1000, alpha = 0.2)
axs[1].set_ylabel("LTS-weighted distance for matched routes (km)")
axs[1].set_xlabel("LTS-weighted distance for shortest routes (km)")
axs[1].plot([0,800], [0,800], color = 'k', linestyle = '--', label = r'$y=x$')


axs[1].set_xscale('log')
axs[1].set_yscale('log')

axs[1].set_xlim(0.1, 8*10**1)
axs[1].set_ylim(0.1, 8*10**1)
axs[1].legend()


axs[2].hist(round((df['matched_path_length'] - df['shortest_path_length'])/df['matched_path_length'],5), 
            bins = np.arange(-1, 1,0.1), alpha = 0.5,
           label = "Distance")

axs[2].hist(round((df['matched_path_length_lts_weighted']- df['shortest_path_length_lts_weighted'])/df['matched_path_length_lts_weighted'],5), 
            bins = np.arange(-1, 1,0.1), alpha = 0.5,
            label = "Lts-weighted\ndistance")


axs[2].axvline(np.median((df['matched_path_length']- df['shortest_path_length'])/df['matched_path_length']), color = 'tab:blue',
              linestyle = ":", label = 'Median')

axs[2].axvline(np.median((df['matched_path_length_lts_weighted']
                       - df['shortest_path_length_lts_weighted'])/df['matched_path_length_lts_weighted']), color = 'tab:orange',
              linestyle = ":")

axs[2].set_xlim(-1,1)

axs[2].set_ylabel("Number of trips")
axs[2].set_xlabel("Fractional difference between\nmatched and shortest path")

axs[2].legend()

#axs[1].set_yscale('log')

plt.tight_layout()

plt.savefig("lts_weighted_stats.png", dpi = 300)
# -


