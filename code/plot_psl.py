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

# # Plot choice set attribute correlations and PSL terms

# + id="T2wtCpEgf5ZR"
import pandas as pd
import math
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
# -

#overall_method = "deterministic"
filter_overlapping = False
similarity_threshold = 1
fraction = False # whether to convert variables to fraction
filter_high_detour = True
detour_threshold = 1.35


def corr_plot(df, overall_method, num_alternatives):

    sub_df = df[['path_length_m',
       'trail_length_m', 'cycle_track_length_m', 'bike_lane_length_m',
       'wrong_way_length_m',
       'abs_grade_sum', 'abs_elev_sum', 'net_elev_sum', 'uphill_elev_sum',
       'grade_0_2', 'grade_2_5', 'grade_5_10', 'grade_over_10',
       'grade_neg_0_2', 'grade_neg_2_5', 'grade_neg_5_10', 'grade_over_neg_10',
       'greenspace', 'neighbourhood', 'mixeduse', 'employment', 'shaded_len',
       'avg_vehicle_speed', 'local_road_len', 'collector_len',
       'arterial_len', 'arterial_w_lane_len', 'arterial_w_track_len',
       'collector_w_lane_len', 'collector_w_track_len', 'local_w_infra_len',
        'lts1', 'lts2', 'lts3', 'lts4', 'lts_weighted_length',
       'left_turns', 'right_turns', 'stress_straight', 'left_nosignal',
       'left_control', 'right_control', 'signal', 'path_size_logit',
       'path_size']]
    
    # Compute the correlation matrix
    corr = sub_df.corr()
    
    # Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # Set up the matplotlib figure
    f, ax = plt.subplots(figsize=(11, 9))
    
    # Generate a custom diverging colormap
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    vmax = 1
    # Draw the heatmap with the mask and correct aspect ratio
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=vmax, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .5})
    
    plt.tight_layout()
    
    plt.savefig("{}_choice_set_{}_alts_variable_correlations.png".format(overall_method, num_alternatives), dpi = 300)


# +
num_alternatives = 27
k = 150
overall_method = "doubly_stochastic"

fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, filter_overlapping)

df1 = pd.read_csv(fn) # ds

corr_plot(df1, overall_method, num_alternatives)

# +
num_alternatives = 82
k = 150
overall_method = "doubly_stochastic"

fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, filter_overlapping)

df2 = pd.read_csv(fn) # ds

corr_plot(df2, overall_method, num_alternatives)

# +
num_alternatives = 27
k = 26
#overall_method = "doubly_stochastic"
overall_method = "deterministic"

fn = "data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, filter_overlapping)

df3 =  pd.read_csv(fn) # path labeling

corr_plot(df3, overall_method, num_alternatives)
# -

# ### Supplementary figure

# +
fig, ax = plt.subplots(figsize = (5.5,4.5))

ax.hist(df2['path_size_logit'], bins = np.arange(-4.2, 0.2, 0.2), label = 'Doubly stochastic (81 alternatives)', alpha = 0.5, density = True)
ax.hist(df1['path_size_logit'], bins = np.arange(-4.2, 0.2, 0.2), label = 'Doubly stochastic (26 alternatives)', alpha = 0.5, density = True)
ax.hist(df3['path_size_logit'], bins = np.arange(-4.2, 0.2, 0.2), label = 'Path labeling (26 alternatives)', alpha = 0.5, density =  True)

ax.legend()

ax.set_xlabel("Path size correction value")
ax.set_ylabel("Normalized count")

plt.tight_layout()
plt.savefig("psc_choice_set.pdf")
plt.savefig("psc_choice_set.png", dpi = 200)
# -


