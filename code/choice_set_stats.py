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

# # Choice set stats & maps

import pandas as pd
import numpy as np
import ast, glob
import geopandas as gpd
import seaborn as sns
from tqdm import tqdm
import matplotlib.cm as cm
from itertools import islice
import networkx as nx
from matplotlib import pyplot as plt
import contextily as cx
from matplotlib_scalebar.scalebar import ScaleBar

from functions import create_simplified_graph_from_network, get_start_and_end_nodes, edges_to_centreline_fn

k = 26
#overall_method = "doubly_stochastic"
overall_method = "deterministic"

if overall_method == "doubly_stochastic":
    if k == 60:
        choice_sets = pd.read_csv("{}_path_nodes.csv".format(overall_method))
    else:
        choice_sets = pd.read_csv("{}_path_nodes_k_{}.csv".format(overall_method, k))
if overall_method == "deterministic":
    choice_sets =  pd.read_csv("{}_path_nodes.csv".format(overall_method))

# +
lts = gpd.read_file("data/lts_cycling_2023_centreline_landuse_light.geojson")
utm_crs = lts.estimate_utm_crs()

lts = lts.to_crs(utm_crs)
# -

data_gdf = gpd.read_file("data/trips_bike_score_filtered.geojson")

choice_sets = choice_sets[choice_sets['section_id'].isin(data_gdf['section_id2'])]

# convert path nodes list to string-like for consistency
choice_sets['path_nodes'] = choice_sets['path_nodes'].apply(lambda x: str(x))
# make all path nodes integers for correct duplicate comparisons
choice_sets['path_nodes'] = choice_sets['path_nodes'].apply(lambda x: str([int(j) for j in eval(x)]))

# ## Compare methods

from functions import nodes_to_edges, simplify_network, deduplicate

lts_simple = simplify_network(lts)

map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")
matched_routes_df = pd.read_csv("matched_routes_2023centreline_all_data_GPS_errors_filtered.csv")

# Get lengths and lts-weighted lengths from trip metrics. Here, look at overlap and coverage within methods.

# Calculate overlap for each route with the observed trip

# +
matched_routes_df = matched_routes_df[matched_routes_df['section_id'].isin(choice_sets['section_id'])]
matched_routes_df['route_list'] = matched_routes_df['route'].apply(lambda x: ast.literal_eval(x))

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

# +
methods = []
overlaps = []
section_ids = []
path_ids = []
    
for section_id, section in tqdm(choice_sets.groupby('section_id')):
    
    matched_route = ast.literal_eval(matched_routes_df[matched_routes_df['section_id'] == section_id]['route'].values[0])

    # this will be not quite right because of loops, but here we want overlap in a presence / absence sense
    matched_route_gdf = lts[(lts['centreline_id'].isin(matched_route))]   

    for i, path in section.iterrows():
    
        path_nodes = eval(path['path_nodes'])
        # this is a list of centreline IDs returned by the matching algorithm in the case of the observed trip
        centreline_edges = path['centreline_ids']
            
        # get indices of centreline edges 
        orig_indexes = lts.reset_index().set_index('centreline_id').loc[centreline_edges, 'index']
        # select edges in order to make path gdf
        gdf = lts.loc[orig_indexes]
    
        length_overlap_matched_route = gdf[gdf['centreline_id'].isin(matched_route_gdf['centreline_id'])].length.sum()

        overlaps.append(length_overlap_matched_route)
        #methods.append(method)
        section_ids.append(section_id)
        path_ids.append(path['path_id'])

# +
df = pd.DataFrame()

df['section_id'] = section_ids
df['path_id'] = path_ids
#df['method'] = methods
df['overlap_with_matched'] = overlaps
# -

df.to_csv("data/choice_set_overlap_coverage_{}_k_{}.csv".format(overall_method,k), index = None)

# ## Plot choice set comparisons

# this removes the bottom 5% of scores
score_threshold = 0.001

# filter to remove low scoring map matches
map_match_stats = map_match_stats[map_match_stats['section_id2'].isin(matched_routes_df[matched_routes_df['score'] >= score_threshold]['section_id'])]

# The section above needs to be run for both deterministic and doubly-stochastic choice sets to have the overlap dataframes available.

#df = pd.read_csv("data/choice_set_overlap_coverage_deterministic.csv")
df1 = pd.read_csv("data/choice_set_overlap_coverage_deterministic_k_26.csv")
df2 = pd.read_csv("data/choice_set_overlap_coverage_{}_k_{}.csv".format("doubly_stochastic",150))
#overlap_df = pd.read_csv("data/choice_set_internal_overlap.csv")

df2['method'] = 'doubly_stochastic'

# +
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

choice_sets = pd.read_csv("deterministic_path_nodes.csv")

df1 = df1.merge(choice_sets[['section_id', 'path_id', 'method']], on = ['section_id', 'path_id'])

df1 = df1[df1['method'].isin(keep_weights)]
# -

df = pd.concat([df1, df2]).merge(map_match_stats, left_on = 'section_id', right_on = 'section_id2', how = 'left')

df['fraction_overlap'] = df['overlap_with_matched'] / df['matched_path_length']

# Filter to a set number of alternatives for doubly-stochastic

num_alternatives = 82

df_plot = pd.concat([df[df['method'] != 'doubly_stochastic'], df[(df['method'] == 'doubly_stochastic') & (df['path_id'] < (num_alternatives -2))], 
            df[(df['method'] == 'doubly_stochastic') & (df['path_id'] == df['path_id'].max())]]) # keep turn-miniziming trip

df_plot = df_plot.sort_values(by = ['section_id', 'path_id',  'method'])

max_overlaps_by_section_deterministic = df_plot[~df_plot['method'].isin(['stochastic', 'doubly_stochastic'])].groupby('section_id')['fraction_overlap'].max().reset_index()

max_overlaps_by_section_ds = df_plot[df_plot['method'] == 'doubly_stochastic'].groupby('section_id')['fraction_overlap'].max().reset_index()

colours = cm.tab10(np.linspace(0,1,10))

overlap_thresholds = np.arange(-0.02,1.02, 0.02)

colours2 = cm.Oranges(np.linspace(0.2,1,3))

print(max_overlaps_by_section_ds['fraction_overlap'].mean())

# ### Supplementary figure

# +
fig, axs = plt.subplot_mosaic([['upper left', 'upper right'],
                               ['lower', 'lower']], figsize = (7,7))

axs['upper left'].hist(max_overlaps_by_section_deterministic['fraction_overlap'], bins = np.arange(0,1.05, 0.05), 
            color = colours[0], label = 'Path labeling')

axs['upper left'].axvline(np.quantile(max_overlaps_by_section_deterministic['fraction_overlap'],0.5), linestyle = '--', color = 'k', 
               label = '50th percentile')

axs['upper right'].hist(max_overlaps_by_section_ds['fraction_overlap'], bins = np.arange(0,1.05, 0.05), 
             color = colours2[1], label = "Doubly stochastic (k = 80)")

axs['upper right'].axvline(np.quantile(max_overlaps_by_section_ds['fraction_overlap'],0.5), linestyle = '--', color = 'k', 
               label = '50th percentile')

for ax in [axs['upper left'], axs['upper right']]:

    ax.set_xlim(0,1)
    ax.set_xlabel("Highest overlap with observed\nroute within choice set")

    ax.legend(fontsize = 9)

axs['upper left'].set_ylabel("Number of trips")

# deterministic
count, bins = np.histogram(max_overlaps_by_section_deterministic['fraction_overlap'], bins = overlap_thresholds)
axs['lower'].plot(bins[1:][::-1], np.cumsum(count[::-1]) / np.sum(count), label = 'Path labeling')

# doubly-stochastic
count, bins = np.histogram(max_overlaps_by_section_ds['fraction_overlap'], bins = overlap_thresholds)
axs['lower'].plot(bins[1:][::-1], np.cumsum(count[::-1]) / np.sum(count), 
                  color = colours2[1])

axs['lower'].set_ylim(0,1)
axs['lower'].set_xlim(0,1)

axs['lower'].set_ylabel("Cumulative fraction of choice sets")
axs['lower'].set_xlabel("Overlap threshold with observed trip")

axs['upper left'].set_title("A", fontsize = 14, loc = 'left')
axs['upper right'].set_title("B", fontsize = 14, loc = 'left')
axs['lower'].set_title("C", fontsize = 14, loc = 'left')


axs['lower'].axhline((max_overlaps_by_section_deterministic['fraction_overlap'] >= 0.8).sum() / max_overlaps_by_section_deterministic.shape[0], 
                     color = colours[0], 
                    linestyle = ':', linewidth = 1)
axs['lower'].axhline((max_overlaps_by_section_ds['fraction_overlap'] >= 0.8).sum() / max_overlaps_by_section_ds.shape[0], 
                     color = colours2[1], 
                    linestyle = ':', linewidth = 1)

for i, num_alternatives in enumerate([42, 82, 122]):
    df_plot = pd.concat([df[df['method'] != 'doubly_stochastic'], df[(df['method'] == 'doubly_stochastic') 
        & (df['path_id'] < (num_alternatives -2))], 
            df[(df['method'] == 'doubly_stochastic') & (df['path_id'] == df['path_id'].max())]]) # keep turn-miniziming trip
    df_plot = df_plot.sort_values(by = ['section_id', 'path_id',  'method'])

    max_overlaps_by_section_ds_2 = df_plot[df_plot['method'] 
        == 'doubly_stochastic'].groupby('section_id')['fraction_overlap'].max().reset_index()

    count, bins = np.histogram(max_overlaps_by_section_ds_2['fraction_overlap'], bins = overlap_thresholds)
    axs['lower'].plot(bins[1:][::-1], np.cumsum(count[::-1]) / np.sum(count), color = colours2[i],
            label = 'Doubly stochastic (k = {})'.format(num_alternatives-2))

axs['lower'].axvline(0.8, linestyle = '--', color = 'k', label = '80% overlap with choice set')

axs['lower'].legend()

plt.tight_layout()

plt.savefig("choice_set_overlap_comparison.png", dpi = 300)
plt.savefig("choice_set_overlap_comparison.pdf")

# -

print((max_overlaps_by_section_deterministic['fraction_overlap'] >= 0.8).sum() / max_overlaps_by_section_deterministic.shape[0])

print((max_overlaps_by_section_ds['fraction_overlap'] >= 0.8).sum() / max_overlaps_by_section_ds.shape[0])

# +
max_overlaps_by_section_deterministic['method'] = 'path_labeling'
max_overlaps_by_section_ds['method'] = 'doubly_stochastic'

max_overlaps = pd.concat([max_overlaps_by_section_deterministic, max_overlaps_by_section_ds]).merge(map_match_stats, 
                                                                            left_on = 'section_id', right_on = 'section_id2', how = 'left')
# -

max_overlaps['detour_ratio'] = max_overlaps['matched_path_length'] / max_overlaps['shortest_path_length']

# ### Supplementary figure

# +
fig, axs = plt.subplots(2,2, figsize = (7,6))

axs[0,0].scatter(max_overlaps[max_overlaps['method'] == 'path_labeling']['detour_ratio'], 
               max_overlaps[max_overlaps['method'] == 'path_labeling']['fraction_overlap'], alpha = 0.2, 
                s = 10)

axs[0,1].scatter(max_overlaps[max_overlaps['method'] == 'doubly_stochastic']['detour_ratio'], 
               max_overlaps[max_overlaps['method'] == 'doubly_stochastic']['fraction_overlap'], alpha = 0.2, 
                s = 10)

axs[1,0].scatter(max_overlaps[max_overlaps['method'] == 'path_labeling']['matched_path_length'] / 1000, 
               max_overlaps[max_overlaps['method'] == 'path_labeling']['fraction_overlap'], alpha = 0.2,
                s = 10)

axs[1,1].scatter(max_overlaps[max_overlaps['method'] == 'doubly_stochastic']['matched_path_length'] / 1000, 
               max_overlaps[max_overlaps['method'] == 'doubly_stochastic']['fraction_overlap'], alpha = 0.2, 
                s = 10)

for ax in axs[0,:]:
    ax.set_xlabel("Detour ratio")
    #ax.set_xlim(0,25)
    ax.set_xscale('log')

for ax in axs[1,:]:
    ax.set_xlabel("Observed route length (km)")
    #ax.set_xlim(0,25)
    ax.set_xscale('log')

for ax in axs[:,0]:
    ax.set_ylabel("Highest overlap with observed\nroute within choice set")

labels = ['A', 'B', 'C', 'D']

for i, ax in enumerate(axs.flatten()):
    ax.set_ylim(-0.05,1.05)
    ax.set_title(labels[i], fontsize = 14, loc = 'left')

axs[0,0].annotate('Path labeling', fontsize = 14, xy = (0,0), xytext = (0.5, 1.04), 
                  xycoords = 'axes fraction', ha = 'center')

axs[0,1].annotate('Doubly stochastic', fontsize = 14, xy = (0,0), xytext = (0.5, 1.04), 
                  xycoords = 'axes fraction', ha = 'center')

plt.tight_layout()

plt.savefig("overlap_vs_detour_ratio_length.png", dpi = 300)
plt.savefig("overlap_vs_detour_ratio_length.pdf")

# -


