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

# # Compare choice set trimming effect on model results

import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt
import pickle
import biogeme.biogeme as bio
from biogeme import models

k = 150
overall_method = "doubly_stochastic"
#overall_method = "deterministic"
filter_overlapping = False
similarity_threshold = 1
fraction = False # whether to convert variables to fraction
road_class = True
dense_grid = False

if k == 60:
    choice_sets = pd.read_csv("{}_path_nodes_w_observed.csv".format(overall_method))
else:
    choice_sets = pd.read_csv("{}_path_nodes_w_observed_k_{}.csv".format(overall_method,k))

# +
# results files are tagged with the date
if overall_method == "doubly_stochastic":
    if road_class == True:
        date = '2026-07-07'
    else:
        date = '2026-07-06'
    if dense_grid == True:
        date = '2026-08-31'
else:
    date = '2026-07-03'

if road_class == True:
    suffix = "_road_class"
else:
    suffix = ""
# -

beta_labels_dict = {'B_arterial_lane':'Major road w/ bike lane',       
                    'B_arterial_track':'Major road w/ cycle track',
                    'B_avg_speed':'Average vehicle speed (km/h)',
                    'B_collector_infra':'Medium road w/ bike infrastructure',
                     'B_collector_no_infra':'Medium road w/o bike infrastructure',      
                     'B_distance_pref':'Distance (km)',
                  'B_highstress_straight':'Number of high-stress road crossings',
                    'B_local':'Local road',
                    'B_mu_trail':'Trails and off-road paths',
                    'B_neg_2_5':'Grade -5% to -2% (km)',
                    'B_neg_over_5':'Grade below -5% ',
                    'B_path_size_logit':'Path size correction',
                      'B_pos_0_2':'Grade 0% to 2% (km)',
                        'B_pos_2_5':'Grade 2% to 5% (km)', 
                    'B_pos_over_5':'Grade over 5%',
                  'B_shaded_distance':'Shaded length (km)', 
                    'B_total_emplo_distance':'Employment land use (km)', 
                    'B_total_mixed_distance':'Mixed land use (km)',
                 'B_total_natur_distance':'Greenspace',
                    'B_total_turns':'Number of turns',   
                    'B_wrongway_distance':'Wrong-way distance',
                   'B_lts_1':'LTS 1',
                   'B_lts_2':'LTS 2',
                   'B_lts_3':'LTS 3',
                   'B_lts_4':'LTS 4'}

# +
if dense_grid == True:
    params_table = pd.read_csv("params_grid4.txt", header = None, sep = " ")
else:
    params_table = pd.read_csv("params_grid.txt", header = None, sep = " ")

params_table.columns = ['detour_ratio', 'num_alternatives']

# +
rsquarebarnulls = []
choice_set_median = []
choice_set_std = []

dfs = []
for i, row in params_table.iterrows():
    num_alternatives = int(row['num_alternatives'])
    #if num_alternatives > 120:
    #    continue
    trim_threshold = num_alternatives - 2
    detour_threshold = row['detour_ratio']
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, filter_overlapping)
    fn = 'results/{}/route_choice_model_{}_{}{}'.format(date, date, save_fn[26:-4], suffix)

    with open("{}.pickle".format(fn), "rb") as f:
        model = pickle.load(f)
    
    results = pd.read_csv("{}.csv".format(fn))

    # get median choice set size
    choice_sets_subset = pd.concat([choice_sets[choice_sets['path_id'] < trim_threshold], 
                             choice_sets[choice_sets['path_id'].isin([num_alternatives -2, # keep turn-miniziming trip
                                                                      num_alternatives -1])]]) # keep observed trip

    results['num_alternatives'] = num_alternatives
    results['detour_ratio'] = detour_threshold
    results['rhosquarebar'] = model.rhoBarSquareNull
    results['choice_set_median'] = choice_sets_subset.groupby('section_id')['path_id'].count().median()
    results['choice_set_std'] = choice_sets_subset.groupby('section_id')['path_id'].count().std()
    dfs.append(results)

# -

results = pd.concat(dfs).rename(columns = {'Unnamed: 0': 'beta'})

results['label'] = results['beta'].map(beta_labels_dict)

data = results[results['beta'] == 'B_distance_pref'][['num_alternatives', 'detour_ratio', 'Value']]

data = data.rename(columns ={'Value':'B_distance'})

results = results.merge(data, on = ['num_alternatives', 'detour_ratio'])

results['beta_VOD'] = results['Value']  / results['B_distance']

# ### Paper figures 1-2
#
# For figure 1, set road_class = False. For figure 2 set road_class = True.

# +
fig, axs = plt.subplot_mosaic([['upper left', 'upper middle', 'upper right'],
                               ['upper left', 'middle', 'middle right'],
                               ['lower left', 'lower middle', 'lower middle']],
                             figsize = (10,8))

axs['lower left'].axis('off')

data = results[results['beta'] == 'B_distance_pref']
X = data['num_alternatives'].values
Y = data['detour_ratio'].values
Z = data['Value'].values

cs1 = axs['upper middle'].contourf(X.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Y.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Z.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), cmap = 'BrBG_r', vmin = -3.3, vmax = 3.3)

cbar = fig.colorbar(cs1)
cbar.ax.set_ylabel('Distance preference parameter')

if road_class == True:
    var_list = [  'B_arterial_track',     'B_arterial_lane',     'B_mu_trail',         'B_avg_speed',
      'B_collector_infra',           'B_local'          ]
else:
    var_list = ['B_lts_1', 'B_lts_2', 'B_lts_4', 
            'B_wrongway_distance', 'B_pos_over_5', 'B_total_natur_distance']

# LTS 1 or arterial w track
data = results[results['beta'] == var_list[0]]
X = data['num_alternatives'].values
Y = data['detour_ratio'].values
Z = data['beta_VOD'].values

if road_class == True:
    levels = np.arange(-7, 60, 0.5)
    vmin = -5
    vmax = 5
else:
    levels = np.arange(-1.5, 1.5, 0.1)
    vmin = -1
    vmax = 1

cs2 = axs['middle'].contourf(X.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Y.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Z.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]),
                levels = levels,
                cmap = 'BrBG_r', vmin = vmin, vmax = vmax)

cbar = fig.colorbar(cs2)
if road_class == True:
    cbar.ax.set_ylabel('Major road with cycle\ntrack VOD parameter')
else:
    cbar.ax.set_ylabel('LTS 1 VOD parameter')

# LTS 4 or trail

data = results[results['beta'] == var_list[2]]
X = data['num_alternatives'].values
Y = data['detour_ratio'].values
Z = data['beta_VOD'].values

if road_class == True:
    levels = np.arange(-22, 8, 0.5)
    vmin = -6
    vmax = 6
else:
    levels = np.arange(-5, 5.05, 0.5)
    vmin = -4
    vmax = 4

cs = axs['middle right'].contourf(X.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Y.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Z.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]),
                levels = levels,
                cmap = 'BrBG_r', vmin = vmin, vmax = vmax)

cbar = fig.colorbar(cs)
if road_class == True:
    cbar.ax.set_ylabel('Trail VOD parameter')
else:
    cbar.ax.set_ylabel('LTS 4 VOD parameter')

# turns
data = results[results['beta'] == 'B_total_turns']
X = data['num_alternatives'].values
Y = data['detour_ratio'].values
Z = data['Value'].values

if road_class == True:
    levels = np.arange(-0.25, -0.05, 0.01)
    vmin = -0.25
    vmax = 0.25
else:
    levels = np.arange(-0.13, 0.025, 0.01)
    vmin = -0.18
    vmax = 0.18

cs = axs['upper right'].contourf(X.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Y.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]), 
            Z.reshape(np.unique(X).shape[0], np.unique(Y).shape[0]),
                levels = levels,
                cmap = 'BrBG_r', vmin = vmin, vmax = vmax)

cbar = fig.colorbar(cs)
cbar.ax.set_ylabel('Total turns preference parameter')

axs['middle'].set_xlabel("Maximum choice set size")
axs['middle right'].set_xlabel("Maximum choice set size")
axs['middle'].set_ylabel("Detour ratio threshold")
axs['upper middle'].set_ylabel("Detour ratio threshold")

for ax in [axs['upper middle'], axs['upper right'], axs['middle'], axs['middle right']]:
    ax.set_xlim(22,122)
    ax.set_ylim(1.21, 1.78)
    ax.axvline(82, linestyle = ":", color = 'k')
    ax.axhline(1.35, linestyle = ":", color = 'k')

axs['upper middle'].set_xticks([])
axs['upper right'].set_xticks([])
axs['upper right'].set_yticks([])
axs['middle right'].set_yticks([])

# plot vs detour ratio for parameters - left panel
colors = ['green', 'gold', 'firebrick', 'steelblue', 'darkmagenta', 'teal']


ax = axs['upper left']
num_alternatives = 82

ax.xaxis.set_inverted(True)
ax.yaxis.tick_right()
ax.yaxis.set_label_position("right")

for i, var in enumerate(var_list):

    data = results[(results['beta'] == var)
                    & (results['num_alternatives'] == num_alternatives)]

    distance_vals = results[(results['beta'] == 'B_distance_pref')
                    & (results['num_alternatives'] == num_alternatives)]['Value'].values
    
    ax.errorbar(data['beta_VOD'],
                    data['detour_ratio'],
                 xerr = 
                data['Rob. Std err'] / np.abs(distance_vals), marker = 'o', alpha =0.6,
               label = beta_labels_dict[var], linestyle = ":", color = colors[i])


ax.set_ylabel("Detour ratio threshold")
ax.set_xlabel("VOD space parameter estimate")
ax.axhline(1.35, linestyle = ":", color = 'k')
ax.axvline(0, linestyle = '-', color = 'k', linewidth = 0.5)

if road_class == False:
    ax.legend(loc = 'upper left', fontsize =9)

# plot vs choice set size - bottom panel

ax = axs['lower middle']
detour_ratio = 1.35

for i, var in enumerate(var_list):

    data = results[(results['beta'] == var)
                    & (results['detour_ratio'] == detour_ratio)]

    distance_vals = results[(results['beta'] == 'B_distance_pref')
                    & (results['detour_ratio'] == detour_ratio)]['Value'].values
    
    ax.errorbar(data['num_alternatives'],
                data['beta_VOD'], yerr = 
                data['Rob. Std err'] / np.abs(distance_vals), marker = 'o', alpha =0.6,
               label = beta_labels_dict[var], linestyle = ":", color = colors[i])


ax.axhline(0, linestyle = '-', color = 'k', linewidth = 0.5)


if road_class == True:
    loc = 'upper right'
else:
    loc = 'upper left'
ax.legend(loc = loc, fontsize =9, ncol = 2)

if road_class == False:
    ax2 = ax.inset_axes([0.65, 0.68, 0.33, 0.29])
    ax2.errorbar(data['num_alternatives'], data['choice_set_median'], yerr = data['choice_set_std'], color = 'grey', marker = 's', linestyle = "--")
    
    ax2.set_yticks([0,25, 50])
    ylabels = ax2.get_yticklabels()
    ax2.set_yticklabels(ylabels, color = 'grey')
    
    ax2.set_xticks([20, 40, 60, 80, 100, 120])
    xlabels = ax2.get_xticklabels()
    ax2.set_xticklabels(xlabels, color = 'grey')
    
    ax2.set_ylabel("Median\nchoice\nset size", color = 'grey')
    ax2.set_xlabel("Maximum choice set size", color = 'grey')

if road_class == True:
    ax.set_ylim(-5, 5)
else:
    ax.set_ylim(-0.5, 3.75)
    
ax.set_ylabel("VOD space parameter estimate")
ax.set_xlabel("Maximum choice set size")

ax.axvline(82, linestyle = ":", color = 'k')

axs['upper left'].set_title("A", fontsize = 16, loc = 'left')
axs['upper middle'].set_title("B", fontsize = 16, loc = 'left')
axs['upper right'].set_title("C", fontsize = 16, loc = 'left')
axs['middle'].set_title("D", fontsize = 16, loc = 'left')
axs['middle right'].set_title("E", fontsize = 16, loc = 'left')
axs['lower middle'].set_title("F", fontsize = 16, loc = 'left')

plt.tight_layout()

if dense_grid == True:
    suffix2 = "_dense"
else:
    suffix2 = ""

plt.savefig("threshold_results_comparison{}{}.pdf".format(suffix, suffix2))
plt.savefig("threshold_results_comparison{}{}.png".format(suffix, suffix2), dpi = 300)
# -

# Distance remains sensitive to detour ratio threshold, but VOD space parameters do stabilize

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.errorbar(data['num_alternatives'], data['choice_set_median'], yerr = data['choice_set_std'], color = 'grey', marker = 's', linestyle = "--")

ax.set_yticks([0,25, 50])
ylabels = ax.get_yticklabels()
ax.set_yticklabels(ylabels, color = 'grey')

ax.set_xticks([20, 40, 60, 80, 100, 120])
xlabels = ax.get_xticklabels()
ax.set_xticklabels(xlabels, color = 'grey')

ax.set_ylabel("Median choice set size", color = 'grey')
ax.set_xlabel("Maximum choice set size", color = 'grey')

plt.tight_layout()
plt.savefig("median_vs_maximum_choice_set_size.png", dpi = 250)

# +
fig, axs = plt.subplots(1,2, figsize = (8,4))

detour_ratio = 1.35



if road_class == True:
    var_list = [ 'B_distance_pref',  'B_arterial_track',     'B_arterial_lane',     'B_mu_trail',        
      'B_collector_infra',   'B_collector_no_infra',     
               'B_local',  'B_avg_speed' ]
    colors = ['grey', 'blue', 'orange', 'green',  'gold', 'firebrick', 'springgreen',  'deepskyblue']
else:
    var_list = ['B_distance_pref', 'B_lts_1', 'B_lts_2', 'B_lts_4', 
            'B_wrongway_distance',  'B_total_natur_distance']
    colors = ['grey', 'green', 'gold', 'firebrick', 'steelblue',  'teal']



for i, var in enumerate(var_list):

    data = results[(results['beta'] == var)
                    & (results['detour_ratio'] == detour_ratio)]
    
    axs[0].errorbar(data['num_alternatives'],
                data['Value'], yerr = 
                data['Rob. Std err'], marker = 'o', alpha =0.6,
               label = beta_labels_dict[var], linestyle = ":", 
                   color = colors[i])

#ax.plot(num_alternatives_list, rsquarebarnulls)

axs[0].axhline(0, linestyle = '-', color = 'k', linewidth = 0.5)


#axs[0].set_ylim(-1.8, 0.4)

axs[0].set_ylabel("Preference parameter estimate")
axs[0].set_xlabel("Maximum choice set size")

for i, var in enumerate(var_list):

    data = results[(results['beta'] == var)
                    & (results['detour_ratio'] == detour_ratio)]

    distance_vals = results[(results['beta'] == 'B_distance_pref')
                    & (results['detour_ratio'] == detour_ratio)]['Value'].values
    
    axs[1].errorbar(data['num_alternatives'],
                data['beta_VOD'], yerr = 
                data['Rob. Std err'] / np.abs(distance_vals) , marker = 'o', alpha =0.6,
               label = beta_labels_dict[var], linestyle = ":", 
                   color = colors[i])


axs[1].legend(loc = 'lower right', fontsize =8, ncol = 1)

axs[1].axhline(0, linestyle = '-', color = 'k', linewidth = 0.5)


axs[1].set_ylim(-50,10)

axs[1].set_ylabel("VOD parameter estimate")
axs[1].set_xlabel("Maximum choice set size")

plt.tight_layout()
plt.savefig("choice_set_size_vs_params_k_{}_detour_{}{}.png".format(k, detour_ratio, suffix), dpi = 250)
# -

# ## Presentation plots

# +

# plot vs detour ratio for parameters - left panel
colors = ['green', 'gold', 'firebrick', 'steelblue', 'darkmagenta', 'teal']

fig, ax = plt.subplots(figsize = (5,4))
num_alternatives = 22

ax.fill_between((1.1, 1.9), 0, 1.5, color = 'darkorange', alpha = 0.1) 
ax.fill_between((1.1, 1.9), -2, 0, color = 'darkgreen', alpha = 0.1) 

ax.axhline(0, linestyle = '-', color = 'k', linewidth = 0.5)

data = results[(results['beta'] == 'B_distance_pref')
                    & (results['num_alternatives'] == num_alternatives)]
    
ax.errorbar(data['detour_ratio'], data['Value'],
                 yerr = 
                data['Rob. Std err'] , marker = 'o', alpha =0.6,
               label = beta_labels_dict[var], linestyle = ":", color = 'k')



ax.set_xlim(1.19, 1.81)
ax.set_ylim(-2, 0.35)

ax.set_xlabel("Detour ratio threshold")
ax.set_ylabel("Distance preference parameter")

plt.tight_layout()

plt.savefig("distance_pref_vs_detour_{}_alts.png".format(num_alternatives), dpi = 250)

# +
fig, ax = plt.subplots(figsize = (5,4))

detour_ratio = 1.78

var = 'B_distance_pref'

data = results[(results['beta'] == var)
                    & (results['detour_ratio'] == detour_ratio)]

ax.fill_between((15, 130), 0, 1.5, color = 'darkorange', alpha = 0.1) 
ax.fill_between((15,130), -2, 0, color = 'darkgreen', alpha = 0.1) 
    
ax.errorbar(data['num_alternatives'],
                data['Value'], yerr = 
                data['Rob. Std err'], marker = 'o', alpha =0.6,
               label = beta_labels_dict[var], linestyle = ":", 
                   color = 'k')

#ax.plot(num_alternatives_list, rsquarebarnulls)

ax.axhline(0, linestyle = '-', color = 'k', linewidth = 0.5)


ax.set_xlim(18, 126)
ax.set_ylim(-0.9, 0.3)

#axs[0].set_ylim(-1.8, 0.4)

ax.set_ylabel("Distance preference parameter")
ax.set_xlabel("Maximum choice set size")


plt.tight_layout()
plt.savefig("distance_pref_vs_choice_set_size_k_{}_detour_{}{}.png".format(k, detour_ratio, suffix), dpi = 250)
# -


