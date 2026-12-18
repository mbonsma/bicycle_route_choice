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

# ## Supplementary plots: choice set examples

import pandas as pd
import numpy as np
import ast, glob
import geopandas as gpd
from tqdm import tqdm
import matplotlib.cm as cm
from itertools import islice
import networkx as nx
from matplotlib import pyplot as plt
import contextily as cx
from matplotlib_scalebar.scalebar import ScaleBar

from functions import create_simplified_graph_from_network, get_start_and_end_nodes

# Parameter combinations used in paper:
#
# | Section ID | Choice set | Number of alternatives | Description |
# | ---- | ---- | ---- | ---- |
# | 64a9cc0d78d55d4f84dfb137 | Doubly stochastic | 32 | Low probability-weighted overlap example |
# | 64b41923c88aff0dd4ab08260 | Doubly stochastic | 32 | High probability-weighted overlap example |
# | 64b41923c88aff0dd4ab08260 | Deterministic | 27 | Path-labeling choice set example | 
# | --- | Doubly stochastic | 152 | Detour ratio vs order added to choice set |

overall_method = "doubly_stochastic"
#overall_method = "deterministic"
k = 150
#k = 26
#num_alternatives = 27
num_alternatives = 152 # truncate to a certain number

# these ones have duplicates dropped already
if k == 60:
    choice_sets = pd.read_csv("{}_path_nodes_w_observed.csv".format(overall_method))
else:
    choice_sets = pd.read_csv("{}_path_nodes_w_observed_k_{}.csv".format(overall_method, k))

# Presentation examples: 648bd083f94efaadec599d88, 64af476ad85b697312601785, 64905cf2e718e1bf2048def3

# filter to num_alternatives
choice_sets = choice_sets[(choice_sets['path_id'] < num_alternatives -2) 
            | (choice_sets['path_id'] >= k)]

trip_metrics = pd.read_csv("data/trip_metrics_152_alternatives_doubly_stochastic_k_150_filtered_False.csv")

map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")
matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

choice_sets_wo_observed = trip_metrics[trip_metrics['path_id'] < trip_metrics['path_id'].max() -1 ]# also remove turn-minimizing
choice_sets_wo_observed = choice_sets_wo_observed.merge(map_match_stats[['section_id2', 'shortest_path_length']],
                                                       left_on = 'section_id', right_on = 'section_id2', how = 'left')

choice_sets_wo_observed['detour_ratio'] = choice_sets_wo_observed['path_length_m'] / choice_sets_wo_observed['shortest_path_length']

# +
mean_longest_path = []
std_longest_path = []

for i in tqdm(range(choice_sets_wo_observed['path_id'].max()+1)):
    df = choice_sets_wo_observed[choice_sets_wo_observed['path_id'] <= i]
    mean_longest_path.append(df.groupby('section_id')['detour_ratio'].max().mean())
    std_longest_path.append(df.groupby('section_id')['detour_ratio'].max().std())
    

# -

# ### Supplementary figure

# +
fig, axs = plt.subplots(1,2, figsize = (8,4))
axs[0].plot(np.arange(0, 150), choice_sets_wo_observed.groupby('path_id')['detour_ratio'].mean(), 
       marker = 'o', markersize = 5)

axs[0].set_ylabel("Average detour ratio from shortest path\nacross entire choice set")
axs[0].set_xlabel("Order added to choice set")

axs[0].set_xlim(-1,120)

#axs[1].errorbar(np.arange(choice_sets_wo_observed['path_id'].max()+1), 
#            mean_longest_path, yerr = std_longest_path,       marker = 'o')

axs[1].plot(np.arange(choice_sets_wo_observed['path_id'].max()+1), 
            mean_longest_path, marker = 'o', markersize = 5, linewidth = 1)

axs[1].set_ylabel("Average detour ratio for\nlongest path in choice set")
axs[1].set_xlabel("Order added to choice set")

axs[1].set_xlim(-1,120)

axs[0].set_title("A", loc = 'left', fontsize = 14)
axs[1].set_title("B", loc = 'left', fontsize = 14)


plt.tight_layout()
plt.savefig("detour_ratio_vs_choice_set_position.pdf")
# -

# ## Map plots

from functions import plot_matches

from functions import nodes_to_edges, simplify_network, deduplicate

# +
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

lts_simple = simplify_network(lts)

data_gdf = gpd.read_file("data/trips_bike_score_filtered.geojson")

colors = cm.tab20(np.linspace(0,1, 20))


def plot_matches(section_id, best_route, score, data_gdf, lts, savefig=True, close=True, basemap = True, 
                 lts_colour = False, lts_alpha = 0.3, buffer = 250, ax = None):

    # cartodb now requires a (free) api key: https://carto.com/basemaps/apikey/
    with open("cartodb_api_key.txt","r") as carto_file:
        cartodb_key = carto_file.read()

    # view the URLS for a provider by calling e.g. cx.providers.CartoDB.Voyager
    url = 'https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=' + cartodb_key
    
    if ax == None:
        fig, ax = plt.subplots(figsize = (10,10)) 

    if len(data_gdf[data_gdf['section_id2'] == section_id]) == 0:
        print('Setion not found in data GDF')
        return
        
    minx = data_gdf[data_gdf['section_id2'] == section_id].bounds.minx.min()
    maxx = data_gdf[data_gdf['section_id2'] == section_id].bounds.maxx.max()
    miny = data_gdf[data_gdf['section_id2'] == section_id].bounds.miny.min()
    maxy = data_gdf[data_gdf['section_id2'] == section_id].bounds.maxy.max()

    if lts_colour == True:
        color = lts.cx[minx-buffer:maxx+buffer, miny-buffer:maxy+buffer]['colour']
    else:
        color = 'b'
    
    lts.cx[minx-buffer:maxx+buffer, miny-buffer:maxy+buffer].plot(ax = ax, alpha = lts_alpha, linewidth = 0.5, 
                                                                  label = 'Road and path network', color = color)
    lts[lts['centreline_id'].isin(best_route)].plot(ax =ax, color = 'g', linewidth = 2.5, alpha = 0.7, label = 'Observed route')
    data_gdf[data_gdf['section_id2'] == section_id].iloc[[0]].plot(ax = ax, marker = '*', markersize = 100, color = 'r', label = 'Route start',
                                                                  zorder = 5)
    # yellow is later time, blue is earlier time
    data_gdf[data_gdf['section_id2'] == section_id].plot(ax = ax, column = 'ts', label = 'GPS points', zorder = 4.5, cmap = 'viridis_r')
    # mark the start node

    max_extent = np.max([maxx-minx, maxy-miny])

    # I find the automatic zoom doesn't work great
    if max_extent < 1000:
        zoom = 16
    else: 
        zoom = 15

    if basemap == True:
        cx.add_basemap(ax = ax, zoom = zoom, crs = lts.crs, source=url)
    ax.set_xlim(minx-buffer, maxx+buffer)
    ax.set_ylim(miny-buffer, maxy+buffer)
    # north arrow and scalebar
    ax.add_artist(ScaleBar(1, location = 'lower right')) 
    ax.annotate("N", xy=(0.95,0.88), xytext=(0.95, 0.8), xycoords = 'axes fraction', horizontalalignment='center',
                arrowprops={"arrowstyle":"wedge",  "facecolor":"k"})

    ax.legend()
    ax.set_xticks([])
    ax.set_yticks([])
    #if score < 0.01:
    #    ax.set_title("Section = {}, Score = {}".format(section_id, round(score,4)))
    #else:
    #    ax.set_title("Section = {}, Score = {}".format(section_id, round(score,2)))
    plt.tight_layout()

    if savefig==True:
        plt.savefig("map_match_{}.png".format(section_id), dpi = 200)
    if close==True:
        plt.close()

    return ax


# +
#section_id = "64ad92b528bb1c739490dd3a0" # poster plot
section_id = '64b41923c88aff0dd4ab08260' # paper

# low p weighted overlap:
section_id = '64a9cc0d78d55d4f84dfb137' # paper

# +
# matched and shortest route + choice set
fig, ax = plt.subplots(figsize = (10,10)) 
edges = ast.literal_eval(map_match_stats[map_match_stats['section_id2'] == section_id]['shortest_path_edges'].values[0])
matched_route = ast.literal_eval(matched_routes_df[matched_routes_df['section_id'] == section_id]['route'].values[0])
score = matched_routes_df[matched_routes_df['section_id'] == section_id]['score'].values[0]

shortest = lts_simple[(lts_simple['edge1'].isin(edges)) |
        (lts_simple['edge2'].isin(edges))]


choice_set = choice_sets[(choice_sets['section_id'] == section_id)]

ind = 0
for j, row in choice_set.iterrows():
    if row['method'] == 'observed':
        continue
    # get dataframe edges from nodes
    nodelist = ast.literal_eval(row['path_nodes'])

    # get list of edges
    edges = []
    for n in range(len(nodelist)-1):
        edge = (nodelist[n], nodelist[n+1])
        edges.append(edge)

    path_gdf = lts_simple[(lts_simple['edge1'].isin(edges)) |
        (lts_simple['edge2'].isin(edges))]    
    path_gdf.plot(ax =ax, color = 'k', alpha = 0.2, linewidth = 4, label = 'Choice set')
    ind += 1

plot_matches(section_id, matched_route, score, data_gdf, lts, ax = ax, close=False, savefig=False, buffer = 1500)

shortest.plot(ax =ax, color = 'orange', alpha = 0.5, linewidth = 4, label = 'Shortest route')


# rearrange legend
h, l = ax.get_legend_handles_labels()
#l2 = l[:2] + [l[4]] + l[2:4] + [l[9]] + [l[14]] + [l[24]]
#h2 = h[:2] + [h[4]] + h[2:4] + [h[9]] + [h[14]] + [h[24]]

minx = data_gdf[data_gdf['section_id2'] == section_id].bounds.minx.min()
maxx = data_gdf[data_gdf['section_id2'] == section_id].bounds.maxx.max()
miny = data_gdf[data_gdf['section_id2'] == section_id].bounds.miny.min()
maxy = data_gdf[data_gdf['section_id2'] == section_id].bounds.maxy.max()

ax.set_xlim(minx-1400, maxx+1200)
ax.set_ylim(miny-800, maxy+900)

ax.legend(h[-5:] + h[-6:-5], l[-5:] + l[-6:-5], loc = 'upper left').set_zorder(22)

plt.savefig("map_match_{}_{}_choice_set_k_{}_{}_alts.png".format(section_id, overall_method, k, num_alternatives), dpi = 200)
plt.savefig("map_match_{}_{}_choice_set_k_{}_{}_alts.pdf".format(section_id, overall_method, k, num_alternatives))
#plt.close()
