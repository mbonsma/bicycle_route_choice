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

# # Sensitivity testing on trip length threshold

import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt
import pickle
import biogeme.biogeme as bio
from biogeme import models

num_alternatives =82
k = 150
overall_method = "doubly_stochastic"
#overall_method = "deterministic"
filter_overlapping = False
similarity_threshold = 1
detour_threshold = 1.35
remove_short_trips = False
short_threshold = 500
fraction = False # whether to convert variables to fraction
road_class = False

# +
if remove_short_trips == True:
    short_trips_suffix = "_remove_short_{}".format(short_threshold)
else:
    short_trips_suffix = ""

if filter_overlapping == True:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_filtered_{}_{}_percent{}.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, filter_overlapping,
                                                            int(similarity_threshold*100), short_trips_suffix)
else:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_filtered_{}{}.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold,  filter_overlapping, short_trips_suffix)
# -

if road_class == True:
    date = "2026-07-07"
else:
    date = "2026-07-06"
if remove_short_trips == True:
    date = "2026-08-31"
simple = False

# ### Import model results

# +
if road_class == True:
    road_class_suffix = "_road_class"
else:
    road_class_suffix = ""

fn = 'results/{}/route_choice_model_{}_{}{}'.format(date, date, save_fn[26:-4], road_class_suffix)

with open("{}.pickle".format(fn), "rb") as f:
    model = pickle.load(f)

results = pd.read_csv("{}.csv".format(fn))

results_500 = pd.read_csv("results/2026-08-31/route_choice_model_2026-08-31_82_alts_doubly_stochastic_k_150_detour_1.35_filtered_False_remove_short_500.csv")
results_1000 = pd.read_csv("results/2026-08-31/route_choice_model_2026-08-31_82_alts_doubly_stochastic_k_150_detour_1.35_filtered_False_remove_short_1000.csv")
# -

beta_labels_dict = {'B_arterial_lane':'Major road w/ bike lane',       
                    'B_arterial_track':'Major road w/ cycle track',
                    'B_avg_speed':'Avg vehicle speed (km/h)',
                    'B_collector_infra':'Medium road w/ bike infrastructure',
                     'B_collector_no_infra':'Medium road w/o bike infrastructure',      
                     'B_distance_pref':'Total distance',
                  'B_highstress_straight':'# high-stress road crossings',
                    'B_local':'Local road',
                    'B_mu_trail':'Trails and off-road paths',
                    'B_neg_2_5':'Downhill',
                    'B_neg_over_5':'Steep downhill',
                    'B_path_size_logit':'Path size correction',
                      'B_pos_0_2':'Flat (slight uphill)',
                        'B_pos_2_5':'Uphill', 
                    'B_pos_over_5':'Steep uphill',
                  'B_shaded_distance':'Shaded length', 
                    'B_total_emplo_distance':'Employment land use', 
                    'B_total_mixed_distance':'Mixed land use ',
                 'B_total_natur_distance':'Green space',
                    'B_total_turns':'# turns',   
                    'B_wrongway_distance':'Wrong-way travel',
                   'B_lts_1':'LTS 1 (lowest stress)',
                   'B_lts_2':'LTS 2 (low stress)',
                   'B_lts_3':'LTS 3 (high stress)',
                   'B_lts_4':'LTS 4 (highest stress)'}

results = results.rename(columns = {'Unnamed: 0': 'beta'})
results_500 = results_500.rename(columns = {'Unnamed: 0': 'beta'})
results_1000 = results_1000.rename(columns = {'Unnamed: 0': 'beta'})

results['label'] = results['beta'].map(beta_labels_dict)
results_500['label'] = results_500['beta'].map(beta_labels_dict)
results_1000['label'] = results_1000['beta'].map(beta_labels_dict)

plot_results = results[results['beta'] != 'B_path_size_logit'].sort_values(by = 'Value')
plot_results_500 = results_500[results_500['beta'] != 'B_path_size_logit'].sort_values(by = 'Value')
plot_results_1000 = results_1000[results_1000['beta'] != 'B_path_size_logit'].sort_values(by = 'Value')

print(model.rhoBarSquareNull)

# Utility for path $i$ in choice situation $k$: 
#
# $$U_{ik} = \sum_x (\beta_x X_{ik})+ \beta_{PSC} PSC_k + \epsilon_{ik}$$
#
# $x$: path attribute 
# $PSC$: path size correction factor
# $\epsilon_{ik}$
#
# $$PSC_i = -\sum_{a \in \Gamma_i} \left( \frac{L_a}{L_i} \text{ln} \sum_{l \in C} \delta_{al}\right) $$ 

plot_results_500 = plot_results_500.merge(plot_results_1000[['beta', 'Value', 'Rob. Std err']], on = 'beta', suffixes = ['_500', '_1000'])

plot_results = plot_results.merge(plot_results_500[['beta', 'Value_500', 'Rob. Std err_500', 'Value_1000', 'Rob. Std err_1000']], on = 'beta')

# +
fig_height = 6.5
fig, ax = plt.subplots(1,1, figsize = (8,fig_height)) 
                        
yvals = np.arange(plot_results.shape[0])
shift = 0.3

ax.errorbar(plot_results['Value'], yvals + shift, xerr = plot_results['Rob. Std err'], 
           marker = 'o', linestyle = 'None', color = 'k', label = "300 m", elinewidth = 0.5)

ax.errorbar(plot_results['Value_500'], yvals, xerr = plot_results['Rob. Std err_500'], 
           marker = 'v', linestyle = 'None', color = 'k', label = "500 m", alpha = 0.6)

ax.errorbar(plot_results['Value_1000'], yvals - shift, xerr = plot_results['Rob. Std err_1000'], 
           marker = '*', linestyle = 'None', color = 'k', label = "1000 m", alpha = 0.4)

ax.set_yticks(yvals)
ax.set_yticklabels(plot_results['label'])

ax.axvline(0, linestyle = '--', color = 'k')
ax.set_xlabel("Parameter estimate")

ax.legend()

plt.tight_layout()
plt.savefig("parameter_results_{}_distance_threshold.png".format(fn), facecolor = 'None', dpi = 300)
plt.savefig("parameter_results_{}_distance_threshold.pdf".format(fn))
