# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:light,md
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

# # Create parameter grid sweeping detour ratio and choice set size

import numpy as np
import pandas as pd
from tqdm import tqdm

# whether to run with a denser parameter spacing for debugging
dense_grid = False

map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")

map_match_stats = map_match_stats[map_match_stats['shortest_path_length'] > 0]

num_alternatives_list = np.arange(22, 153, 10)
num_alternatives_list2 = np.arange(22, 153, 5)
#num_alternatives_list = np.arange(27, 153, 10)

map_match_stats['detour_ratio'] = map_match_stats['matched_path_length'] / map_match_stats['shortest_path_length']
detour_ratios_list = np.quantile(map_match_stats['detour_ratio'], [0.75, 0.775, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.95]).round(2)

# also try with a finer resolution
detour_ratios_list2 = np.quantile(map_match_stats['detour_ratio'], np.arange(0.75, 0.96, 0.0125)).round(2)

# +
if dense_grid == True:
    d, n = np.meshgrid(detour_ratios_list2, num_alternatives_list2[:-6])
    fn = 'params_grid4.txt'
else:
    d, n = np.meshgrid(detour_ratios_list, num_alternatives_list)
    fn = 'params_grid.txt' 

params_table = pd.DataFrame()
params_table['detour_ratio'] =  d.flatten()
params_table['num_alternatives'] = n.flatten()

params_table.to_csv(fn, sep = " ", index = None, header = None)
