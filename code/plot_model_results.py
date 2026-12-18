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

# # Plot fitted model results

import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt
import pickle, math
import biogeme.biogeme as bio
from biogeme import models

detour_threshold = 1.35
fraction = False # whether to convert variables to fraction

# ### Import model results

results_all = []
counter = 1
for road_class in [False, True]:
    if road_class == True:
        road_class_suffix = "_road_class"
        date = "2026-07-07"
    else:
        road_class_suffix = ""
        date = "2026-07-06"
    for overall_method in ["doubly_stochastic", "deterministic"]:
        if overall_method == "doubly_stochastic":
            k = 150
            num_alternatives = 82
        else:
            k = 26
            num_alternatives = 27
            date = "2026-07-03"
        
        fn = 'results/{}/route_choice_model_{}_{}_alts_{}_k_{}_detour_{}_filtered_False{}.csv'.format(
                                 date, date, num_alternatives, overall_method, k, 
                                 detour_threshold, road_class_suffix)

        results = pd.read_csv(fn)
        results['road_class'] = road_class
        results['method'] = overall_method
        results['model'] = counter
        
        results_all.append(results)
        counter += 1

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

results = pd.concat(results_all)
results = results.rename(columns = {'Unnamed: 0': 'beta'})
results['label'] = results['beta'].map(beta_labels_dict)

# convert to VOD space
for model in np.arange(1,5):
    results.loc[results['model'] == model, 'beta_vod'] = results[results['model'] == model]['Value'] / results[(results['beta'] == 'B_distance_pref')
                                                    & (results['model'] == model)]['Value'].values[0]
    results.loc[results['model'] == model, 'std_err_vod'] = np.abs(results[results['model'] == model]['Rob. Std err'] / results[(results['beta'] == 'B_distance_pref')
                                                    & (results['model'] == model)]['Value'].values[0])

assert np.all(results[(results['beta'] == 'B_distance_pref')]['beta_vod'] == 1)

# VOD space plot

plot_results_vod = results[~results['beta'].isin(['B_path_size_logit', 'B_distance_pref', 
                                                  'B_highstress_straight', 'B_total_turns', 'B_avg_speed'])]
plot_results = results[results['beta'].isin(['B_path_size_logit', 'B_distance_pref', 
                                                  'B_highstress_straight', 'B_total_turns', 'B_avg_speed'])]

lts_beta = ['B_lts_1', 'B_lts_2', 'B_lts_4']
roadclass_beta = ['B_local', 'B_arterial_lane', 'B_collector_no_infra', 'B_collector_infra',
                 'B_arterial_track', 'B_mu_trail']

# Plot: LTS categories, then road-specific, then all the others sorted by LTS

# +
fig, axs = plt.subplots(2,1, figsize = (8, 12), 
                        gridspec_kw = {'height_ratios': [len(plot_results_vod['beta'].unique()),
                                                         len(plot_results['beta'].unique())]})

labels = []
yvals = np.arange(len(plot_results_vod['beta'].unique()))
shift = 0.15

# plot lts and road class - separate categories
df = plot_results_vod[(plot_results_vod['model'] == 1)
                & (plot_results_vod['beta'].isin(lts_beta))].sort_values(by = 'beta_vod')
plot_inds = df['beta'].reset_index()
axs[0].errorbar(df['beta_vod'], yvals[::-1][:len(lts_beta)] + shift, 
                xerr = df['std_err_vod'], marker = 'o', linestyle = 'None', color = 'darkgreen', 
               label = "Model 1 (LTS\n + doubly stochastic)")
labels += list(df['label'])

df = plot_results_vod[(plot_results_vod['model'] == 2)
                & (plot_results_vod['beta'].isin(lts_beta))]
df = plot_inds.merge(df, on = 'beta', how = 'left')
axs[0].errorbar(df['beta_vod'], yvals[::-1][:len(lts_beta)] - shift, 
                xerr = df['std_err_vod'], marker = 'o', linestyle = 'None', color = 'sienna', 
               label = "Model 2 (LTS\n + path labeling)")

df = plot_results_vod[(plot_results_vod['model'] == 3)
                & (plot_results_vod['beta'].isin(roadclass_beta))].sort_values(by = 'beta_vod')
plot_inds = df['beta'].reset_index()
axs[0].errorbar(df['beta_vod'], yvals[::-1][len(lts_beta):len(roadclass_beta)+len(lts_beta)] + shift, 
                xerr = df['std_err_vod'], marker = 's', linestyle = 'None', color = 'darkgreen',
                alpha = 0.5,
               label = "Model 3 (Road class\n + doubly stochastic)")
labels += list(df['label'])

df = plot_results_vod[(plot_results_vod['model'] == 4)
                & (plot_results_vod['beta'].isin(roadclass_beta))]
df = plot_inds.merge(df, on = 'beta', how = 'left')
axs[0].errorbar(df['beta_vod'], yvals[::-1][len(lts_beta):len(roadclass_beta)+len(lts_beta)] - shift, 
                xerr = df['std_err_vod'], marker = 's', linestyle = 'None', color = 'sienna', alpha = 0.5,
               label = "Model 4 (Road class\n + path labeling)")


# plot remainder: same categories

colors = ['darkgreen','sienna']*2
shapes = ['o']*2 + ['s']*2
alphas = [1,1, 0.5, 0.5]

for model in np.arange(1,5):
    df = plot_results_vod[(plot_results_vod['model'] == model)
                & ~(plot_results_vod['beta'].isin(roadclass_beta))
                & ~(plot_results_vod['beta'].isin(lts_beta))]
    if model == 1:
        df = df.sort_values(by = 'beta_vod')
        plot_inds = df['beta'].reset_index()
        labels += list(df['label'])
    df = plot_inds.merge(df, on = 'beta', how = 'left')
    axs[0].errorbar(df['beta_vod'], 
                    yvals[::-1][len(lts_beta) + len(roadclass_beta):] + shift*(-model + 3), 
                xerr = df['std_err_vod'], marker = shapes[model-1], 
                    linestyle = 'None', color = colors[model-1], 
                    alpha = alphas[model-1])

#axs[0].errorbar(plot_results_vod['beta_vod_ds'], yvals + shift, xerr = plot_results_vod['std_err_vod_ds'], 
#           marker = 'o', linestyle = 'None', color = 'k', label = "Doubly stochastic choice set")

axs[0].set_yticks(yvals[::-1])
axs[0].set_yticklabels(labels)

axs[0].legend()

axs[0].axvline(0, linestyle = '--', color = 'k')
axs[0].set_xlabel("VOD parameter estimate")

ylims = axs[0].get_ylim()
axs[0].set_ylim(ylims[0]+0.6, ylims[1]-0.6)


## Bottom panel
labels = []
yvals = np.arange(len(plot_results['beta'].unique()))
shift = 0.15

# speed
df = plot_results[(plot_results['model'] == 3)
                & (plot_results['beta'] == 'B_avg_speed')]
axs[1].errorbar(df['Value'], list(yvals[::-1][:len(df)] + shift), 
                xerr = df['Rob. Std err'], marker = 'o', linestyle = 'None', color = 'sienna')
labels += list(df['label'])

df = plot_results[(plot_results['model'] == 4)
                & (plot_results['beta'] == 'B_avg_speed')]
axs[1].errorbar(df['Value'], list(yvals[::-1][:len(df)] - shift), 
                xerr = df['Rob. Std err'], marker = 's', linestyle = 'None', color = 'sienna', 
                alpha = 0.5)

for model in np.arange(1,5):
    df = plot_results[(plot_results['model'] == model)
                & ~(plot_results['beta'] == 'B_avg_speed')]
    if model == 1:
        df = df.sort_values(by = 'Value')
        plot_inds = df['beta'].reset_index()
        labels += list(df['label'])
    df = plot_inds.merge(df, on = 'beta', how = 'left')
    axs[1].errorbar(df['Value'], 
                    yvals[::-1][1:] + shift*(-model + 3), 
                xerr = df['Rob. Std err'], marker = shapes[model-1], 
                    linestyle = 'None', color = colors[model-1], 
                    alpha = model%2 / 2 + 0.5)

axs[1].set_yticks(yvals[::-1])
axs[1].set_yticklabels(labels)


axs[1].axvline(0, linestyle = '--', color = 'k')
axs[1].set_xlabel("Preference space parameter estimate")

plt.tight_layout()
plt.savefig("model_results_detour_{}_combined.pdf".format(detour_threshold))
# -

# ## Results table

beta_labels_dict_table = {'B_arterial_lane': 'Major road w/ bike lane',
 'B_arterial_track': 'Major road w/ cycle track',
 'B_avg_speed': 'Avg vehicle speed (km/h)',
 'B_collector_infra': 'Medium road w/ bike infrastructure',
 'B_collector_no_infra': 'Medium road w/o bike infrastructure',
 'B_distance_pref': 'Total distance',
 'B_highstress_straight': 'Number of high-stress road crossings',
 'B_local': 'Local road',
 'B_mu_trail': 'Trails and off-road paths',
 'B_neg_2_5': 'Downhill',
 'B_neg_over_5': 'Steep downhill',
 'B_path_size_logit': 'Path size correction',
 'B_pos_0_2': 'Flat (slight uphill)',
 'B_pos_2_5': 'Uphill',
 'B_pos_over_5': 'Steep uphill',
 'B_shaded_distance': 'Shaded length',
 'B_total_emplo_distance': 'Employment',
 'B_total_mixed_distance': 'Mixed use ',
 'B_total_natur_distance': 'Green space',
 'B_total_turns': 'Number of turns',
 'B_wrongway_distance': 'Wrong-way travel',
 'B_lts_1': 'LTS 1',
 'B_lts_2': 'LTS 2',
 'B_lts_3': 'LTS 3',
 'B_lts_4': 'LTS 4'}

results['label2'] = results['beta'].map(beta_labels_dict_table)
deterministic_results['label2'] = deterministic_results['beta'].map(beta_labels_dict_table)

results_table = results[['label2', 'Value', 'Rob. Std err', 'Rob. p-value']].merge(
    deterministic_results[['label2', 'Value', 'Rob. Std err', 'Rob. p-value']],
    on = 'label2', suffixes = ['_ds', '_pl'])


# Formatting:
# - Bold any with p < 0.05
# - if p < 0.0001, replace with p < 0.0001
# - add category headings

def format_model_table(df, road_class = False):
    """
    LaTeX formatting for model results table
    """

    # round values
    for col in ['Value_ds',  'Rob. Std err_ds',  'Value_pl',
       'Rob. Std err_pl']:
        df[col] = df[col].round(3)
        df[col] = df[col].astype('object')

    # format p-values

    for col in ['Rob. p-value_ds', 'Rob. p-value_pl']:
    
        df[col] = df[col].astype('object')

        for i, row in df.iterrows():
            if row[col] >= 10**-4:
                exponent = math.ceil(np.abs(np.log10(row[col])))
                exponent = np.max([exponent, 3])
                df.loc[i, col] = round(row[col], exponent)

        for i, row in df.iterrows():
            if row[col] < 0.05: # bold all entries
                for col2 in ['Value_{}'.format(col[-2:]),  'Rob. Std err_{}'.format(col[-2:]),
                            col]:
                    df.loc[i, col2] = r'$\mathbf{' + str(row[col2]) + r'}$'


            if row[col] < 10**-4:
                df.loc[i, col] = r'$\mathbf{<0.0001}$'



    # add extra rows for headers
    len_curr = len(df)

    if road_class == True:
        df.loc[len_curr + 1] = [r'\textbf{Infrastructure and road class}'] + [np.nan]*6
    else:
        df.loc[len_curr + 1] = [r'\textbf{Level of Traffic Stress}'] + [np.nan]*6
        
    df.loc[len_curr + 2] = [r'\textbf{Grade}'] + [np.nan]*6
    df.loc[len_curr + 3] = [r'\textbf{Land use}'] + [np.nan]*6 

    # indent variables
    if road_class == True:
        attributes = ['Major road w/ bike lane', 'Major road w/ cycle track',
              'Medium road w/ bike infrastructure',
          'Medium road w/o bike infrastructure',   'Local road',
            'Trails and off-road paths', 'Downhill','Steep downhill',
         'Flat (slight uphill)',
         'Uphill', 'Steep uphill',
         'Employment',
         'Mixed use ',
         'Green space']
    else:
        attributes = [ 'LTS 1', 'LTS 2', 'LTS 4',
         'Downhill','Steep downhill',
         'Flat (slight uphill)',
         'Uphill', 'Steep uphill',
         'Employment',
         'Mixed use ',
         'Green space']
   
    for var in attributes:
        df.loc[df['label2'] == var, 'label2'] = r'\hspace{3mm} ' + var

    if road_class == True:
        sort_order = [5,22,1,0,4,3,7,8,23,14,13,12,9,10,24,18,16,17,20,15,2,19,6,11]

    else:
        sort_order = [0,18,2,3,4,19,10,9,8,5,6,20,14,12,13,16,11,15,1,7]
        
    df['sort'] = sort_order
    df['sort2'] = df.index.map(dict(zip(sort_order, df.index)))
    
    return df

df2 = format_model_table(results_table, road_class = road_class)

df2.sort_values(by = 'sort2').drop(columns = ['sort', 'sort2']).to_csv("results_table_{}.csv".format(fn[19:]), index = None)

# Simplified version for poster

plot_results_simple = plot_results[plot_results['beta'].isin(['B_pos_0_2', 'B_neg_over_5', 'B_wrongway_distance', 'B_distance_pref',
                            'B_lts_4', 'B_lts_1', 'B_lts_2', 'B_local', 'B_mu_trail',
                            'B_arterial_track', 'B_arterial_lane', 'B_collector_infra',
                            'B_collector_no_infra', 'B_pos_over_5'])]

print(model.rhoBarSquareNull)

# +
fig, ax = plt.subplots(figsize = (4.8,4))

ax.errorbar(plot_results_simple['Value'], plot_results_simple['label'], xerr = plot_results_simple['Rob. Std err'], 
           marker = 'o', linestyle = 'None', color = 'k')

ax.axvline(0, linestyle = '--', color = 'k')
#ax.set_xlabel("Preference parameter estimate")

ax.set_xticks([])
ylims = ax.get_ylim()
xlims = ax.get_xlim()
ax.fill_between((xlims[0],0), ylims[0], ylims[1], color = 'darkorange', alpha = 0.2) 
ax.fill_between((0, xlims[1]), ylims[0], ylims[1], color = 'rebeccapurple', alpha = 0.2) 


ax.annotate("Less\npreferred", xy = (0,-0.06), xytext = (0.3, -0.06), xycoords = 'axes fraction', ha = 'center', 
            va = 'center',
           arrowprops=dict(facecolor='black', shrink=0.05, headlength=2, headwidth=5, width=1))
ax.annotate("More\npreferred", xy = (1,-0.06), xytext = (0.75, -0.06), xycoords = 'axes fraction', ha = 'center', 
            va = 'center',
           arrowprops=dict(facecolor='black', shrink=0.05, headlength=2, headwidth=5, width=1))

if road_class == False:
    ax.set_title("Model with LTS")
else:
    ax.set_title("Model with road class")
ax.set_xlim(xlims)
ax.set_ylim(ylims)
plt.tight_layout()
plt.savefig("parameter_results_poster_{}.png".format(fn), facecolor = 'None', dpi = 300)
plt.savefig("parameter_results_poster_{}.pdf".format(fn))

# -


