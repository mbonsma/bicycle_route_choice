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

# # Predict trips based on estimated parameters

import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt

# +
overall_method = "doubly_stochastic"
#overall_method = "deterministic"
filter_overlapping = False
similarity_threshold = 1
detour_threshold = 1.35
fraction = False # whether to convert variables to fraction
road_class = False

num_alternatives_deterministic = 27
num_alternatives_doubly_stochastic = 82

if overall_method == "doubly_stochastic":
    num_alternatives = num_alternatives_doubly_stochastic # estimation
    k = 150
elif overall_method == "deterministic":
    num_alternatives = num_alternatives_deterministic # estimation
    k = 26
# -

# results file save date
if overall_method == "doubly_stochastic":
    if road_class == True:
        date = '2026-07-07' # road class parameter scan
    else:
        date = '2026-07-06' # lts
elif overall_method == "deterministic":
    date = '2026-07-03'

if filter_overlapping == True:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_fraction_{}_filtered_{}_{}_percent.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, 
                                                                                            filter_overlapping,
                                                            int(similarity_threshold*100))
else:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, 
                                                                                           filter_overlapping)

# get train-validate ids
if date < '2026-06-10':
    training_ids = pd.read_csv("results/2026-04-27/train_trip_ids.csv")
    validation_ids = pd.read_csv("results/2026-04-27/validation_trip_ids.csv")
else: # redid train-test split to keep users grouped & removed validation separation
    training_ids = pd.read_csv("train_trip_ids.csv")
    validation_ids = pd.read_csv("test_trip_ids.csv")

# ### Load choice set

if overall_method == "deterministic":
    choice_sets = pd.read_csv("deterministic_path_nodes.csv")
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

    choice_sets = choice_sets[choice_sets['method'].isin(keep_weights)]

if overall_method == "doubly_stochastic":
    if k == 60:
        choice_sets = pd.read_csv("doubly_stochastic_path_nodes.csv")
        choice_sets['method'] = 'doubly_stochastic'
    else:
        choice_sets = pd.read_csv("doubly_stochastic_path_nodes_k_{}.csv".format(k))
        choice_sets['method'] = 'doubly_stochastic'
elif overall_method == "deterministic":
    choice_sets = pd.read_csv("deterministic_path_nodes.csv")

# Data dictionary for choice set file:
#
# | Column | Description | 
# | -- | -- |
# | section_id | Trip section ID |
# | path_id | Order in which route was added to choice set; highest ID is the observed trip |
# | path_nodes | Network nodes of route | 
# | all remaining columns | $\beta$ parameters for doubly-stochastic choice set generation |

# ### Get predicted parameters

import pickle
import biogeme.biogeme as bio
from biogeme import models

# +
if road_class == True:
    suffix = "_road_class"
else:
    suffix = ""

fn = 'results/{}/route_choice_model_{}_{}{}'.format(date, date, save_fn[26:-4], suffix)
with open("{}.pickle".format(fn), "rb") as f:
    model = pickle.load(f)

results = pd.read_csv("{}.csv".format(fn))
results = results.rename(columns = {'Unnamed: 0': 'beta'})
# -

print(model.rhoBarSquareNull)

# ### Predict route probabilities
#
# $$ U = \beta_L x_L + \beta_1 LTS1 + \beta_2 LTS2 + 0*LTS3 + \beta_4 LTS4 + \beta_{PSL} PSL $$

#whether the trip metrics in metres need to be scaled to km
metres_to_km = {'B_avg_speed':False,        'B_distance_pref':True,  'B_highstress_straight':False,
                'B_lts_1':True,                'B_lts_2':True,                'B_lts_4':True,
              'B_neg_2_5':True,           'B_neg_over_5':True,     
              'B_pos_0_2':True,              'B_pos_2_5':True,           'B_pos_over_5':True,
      'B_shaded_distance':True, 'B_total_emplo_distance':True, 'B_total_mixed_distance':True,
 'B_total_natur_distance':True,          'B_total_turns':False,    'B_wrongway_distance':True, 
               'B_path_size_logit':False, 
                'B_arterial_lane':True,       'B_arterial_track':True, 
                'B_collector_infra':True,   'B_collector_no_infra':True,
               'B_local':True,             'B_mu_trail':True}

#corresponding variable in trip_metrics
trip_metrics_vars = {'B_avg_speed':'avg_vehicle_speed',        'B_distance_pref':'path_length_m', 
                'B_highstress_straight':'stress_straight',
                'B_lts_1':'lts1',                'B_lts_2':'lts2',                'B_lts_4':'lts4',
              'B_neg_2_5':'grade_neg_2_5',           'B_neg_over_5':'grade_over_neg_5',     
              'B_pos_0_2':'grade_0_2',              'B_pos_2_5':'grade_2_5',           'B_pos_over_5':'grade_over_5',
      'B_shaded_distance':'shaded_len', 'B_total_emplo_distance':'employment',
                'B_total_mixed_distance':'mixeduse',
 'B_total_natur_distance':'greenspace',          'B_total_turns':'total_turns',    
                     'B_wrongway_distance':'wrong_way_length_m',
                    'B_path_size_logit':'path_size_logit',
                    'B_arterial_lane':'arterial_w_lane_len',       'B_arterial_track':'arterial_w_track_len',
                    'B_collector_infra':'collector_w_infra',   'B_collector_no_infra':'collector_no_infra',
                    'B_local':'local_road_len',             'B_mu_trail':'trail_length_m'}

# the trip metrics are all in metres and the parameters are estimated in km
results['scale_to_km'] = results['beta'].map(metres_to_km)
results['trip_metrics_var'] = results['beta'].map(trip_metrics_vars)


def aggregate_metrics(trip_metrics):
    """
    Create new columns aggregating others
    """
    # define new grade bins
    trip_metrics['grade_over_neg_5'] = trip_metrics[['grade_neg_5_10', 'grade_over_neg_10']].sum(axis = 1)
    trip_metrics['grade_over_5'] = trip_metrics[['grade_5_10', 'grade_over_10']].sum(axis = 1)
    trip_metrics['total_turns'] = trip_metrics['left_turns'] + trip_metrics['right_turns']
    
    # define aggregated road class columns
    trip_metrics['collector_w_infra'] = trip_metrics['collector_w_lane_len'] + trip_metrics['collector_w_track_len']
    trip_metrics['arterial_no_infra'] = (trip_metrics['arterial_len'] 
                                         - (trip_metrics['arterial_w_track_len'] + trip_metrics['arterial_w_lane_len']))
    # sometimes for rounding reasons a small negative number pops out - set to 0
    trip_metrics.loc[trip_metrics['arterial_no_infra'] < 0, 'arterial_no_infra'] = 0
    trip_metrics['collector_no_infra'] = (trip_metrics['collector_len'] 
                                          - (trip_metrics['collector_w_track_len'] + trip_metrics['collector_w_lane_len']))
    trip_metrics.loc[trip_metrics['collector_no_infra'] < 0, 'collector_no_infra'] = 0

    return trip_metrics


map_match_stats = pd.read_csv("map_match_stats_2023_centreline.csv")
map_match_stats['detour_ratio'] = map_match_stats['matched_path_length'] / map_match_stats['shortest_path_length']
keep_sections = map_match_stats[map_match_stats['detour_ratio'] < detour_threshold]['section_id2']


# handles any parameter specification, road class vs lts
# uses correct num_alternatives and trip metrics
def calculate_utility(num_alternatives, results, overall_method, k, filter_overlapping,
                     training_ids, validation_ids, map_match_stats):
    """
    Calculate route utility from the results and trip metrics.
    All route metrics are the same regardless of the number of alternatives except PSL,
    and the final estimated route probability also depends on the number of alternatives.
    
    """

    # load trip metrics for calculating utility function
    trip_metrics = pd.read_csv("data/trip_metrics_{}_alternatives_{}_k_{}_filtered_{}.csv".format(num_alternatives,
                                                                                 overall_method, k, filter_overlapping))

    trip_metrics = trip_metrics[trip_metrics['section_id'].isin(pd.concat([training_ids, validation_ids])['section_id'])]
    trip_metrics = trip_metrics[trip_metrics['section_id'].isin(keep_sections)] # filter to detour ratio

    trip_metrics = aggregate_metrics(trip_metrics)

    # define utility column
    trip_metrics['utility'] = 0
    # add each parameter's contribution to the total utility - this uses everything, regardless of if significant
    for i, row in results.iterrows():
        if row['scale_to_km'] == True:
            scale = 1000
        else:
            scale = 1
        trip_metrics['utility'] += trip_metrics[row['trip_metrics_var']]* row['Value'] / scale

    trip_metrics['exp_utility'] = np.exp(trip_metrics['utility']) # take exponential of sums of parameters and values
    # construct denominator for each trip
    section_utility_sums = trip_metrics.groupby('section_id')['exp_utility'].sum().reset_index() 
    section_utility_sums = dict(zip(section_utility_sums['section_id'], section_utility_sums['exp_utility']))
    trip_metrics['exp_utility_sum'] = trip_metrics['section_id'].map(section_utility_sums)
    # route probability is exponential of utility divided by sum over choice set
    # note: this includes the observed trip at this point because it was part of the choice set
    trip_metrics['p_route'] = trip_metrics['exp_utility'] / trip_metrics['exp_utility_sum']

    # probabilities sum to 1 for each section ID (by definition)
    assert np.all(np.isclose(trip_metrics.groupby('section_id')['p_route'].sum(),1))

    return trip_metrics


# ### Load choice set overlap with observed trip

# this does not explicitly include the observed trip itself
overlap_df = pd.read_csv("data/choice_set_overlap_coverage_{}_k_{}.csv".format(overall_method,k))

overlap_df = overlap_df.merge(map_match_stats, left_on = 'section_id', right_on = 'section_id2', how = 'left')

overlap_df['fraction_overlap'] = overlap_df['overlap_with_matched'] / overlap_df['matched_path_length']


# ## Probability-weighted overlap
#
# In a dense and overlapping network, it's very hard to get the exact prediction right. Lukawska et al. calculate the "probability-weighted overlap", i.e. multiplying the overlap of each route with the observed by its probability. Here $O_A$ is the fractional overlap between route $A$ and the observed route,  and $p$ is probability, $C$ is the choice. If $O_C = 1$, the observed alternative is chosen with probability $1$. 
#
# $$O_C = \sum_{A \in A_C} p_A O_{A}$$

def probability_weighted_overlap(num_alternatives, results, overall_method, k, filter_overlapping,
                                training_ids, validation_ids, overlap_df, map_match_stats):
    """
    Calculate probability-weighted overlap for trips in the training and validation set.
    For a given choice set limited to num_alternatives, this loads the associated 
    trip_metrics (which differ by choice set size for the PSL term), 
    then uses pre-computed overlaps between each route and the observed trip
    to calculate probability-weighted overlap.
    Note: this INCLUDES the observed trip, since it is always
    added to the choice set in trip_metrics
    
    Inputs:

    Returns:
    
    """
    trip_metrics = calculate_utility(num_alternatives, results, overall_method, k, filter_overlapping,
                     training_ids, validation_ids, map_match_stats)

    # these are the highest-probability routes for each section.
    #predicted_trips = trip_metrics.loc[trip_metrics.groupby('section_id')['p_route'].idxmax()]

    # filter to just the trips given by num_alternatives + turn-minimizing trip (path_id = k)
    if overall_method == "doubly_stochastic":
        overlap_df2 = overlap_df[(overlap_df['path_id'] < num_alternatives-2) 
                | (overlap_df['path_id'] >= k)]
    else:
        overlap_df2 = overlap_df

    # add observed trips - the choice set always includes the observed trip
    add_df = overlap_df2[['section_id']].drop_duplicates()
    add_df['path_id'] = trip_metrics['path_id'].max()
    add_df['fraction_overlap'] = 1

    overlap_df2 = pd.concat([overlap_df2, add_df])
    overlap_df3 = overlap_df2.merge(trip_metrics[['section_id', 'path_id', 'p_route']], on = ['section_id', 'path_id'], how = 'inner')

    overlap_df3 = overlap_df3[['section_id', 'path_id', 'fraction_overlap', 'p_route']]
    overlap_df3['weighted_overlap'] = overlap_df3['fraction_overlap']*overlap_df3['p_route']

    # probabilities should sum to 1
    assert np.all(np.isclose(overlap_df3.groupby('section_id')['p_route'].sum().reset_index()['p_route'], 1))

    # naive equal probability
    # this includes the observed trip
    choice_set_sizes = overlap_df3.groupby('section_id')['path_id'].count().reset_index()
    # naive probability: 1/choice set size for each trip
    choice_set_sizes['p_route_naive'] = 1/choice_set_sizes['path_id']
    overlap_df3 = overlap_df3.merge(choice_set_sizes[['section_id', 'p_route_naive']], on = 'section_id', how = 'left')
    overlap_df3['weighted_overlap_naive'] = overlap_df3['fraction_overlap']*overlap_df3['p_route_naive']
    p_weighted_overlap = overlap_df3.groupby('section_id')['weighted_overlap'].sum().reset_index()
    p_weighted_overlap_naive = overlap_df3.groupby('section_id')['weighted_overlap_naive'].sum().reset_index()

    p_weighted_overlap = p_weighted_overlap.merge(p_weighted_overlap_naive, on = 'section_id')

    return p_weighted_overlap


# +
fraction_higher = []
fraction_higher_train = []
fraction_higher_validate = []
fraction_above_50 = []
fraction_above_50_train = []
fraction_above_50_validate = []
fraction_above_50_naive = []

if overall_method == "doubly_stochastic":
    for num_alternatives in tqdm(np.arange(22, 132, 10)):
        p_weighted_overlap = probability_weighted_overlap(num_alternatives, results, overall_method, k, filter_overlapping,
                                    training_ids, validation_ids, overlap_df, map_match_stats)
        
        fraction_higher.append((p_weighted_overlap['weighted_overlap'] > p_weighted_overlap['weighted_overlap_naive']).sum() 
                               / p_weighted_overlap.shape[0])
        fraction_above_50.append((p_weighted_overlap['weighted_overlap'] > 0.5).sum() / p_weighted_overlap.shape[0])
        
    
        p_weighted_train = p_weighted_overlap[p_weighted_overlap['section_id'].isin(training_ids['section_id'])]
        p_weighted_validate = p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]
    
        fraction_higher_train.append((p_weighted_train['weighted_overlap'] > p_weighted_train['weighted_overlap_naive']).sum() 
                               / p_weighted_train.shape[0])
        fraction_higher_validate.append((p_weighted_validate['weighted_overlap'] > p_weighted_validate['weighted_overlap_naive']).sum() 
                               / p_weighted_validate.shape[0])
    
        fraction_above_50_train.append((p_weighted_train['weighted_overlap'] > 0.5).sum() / p_weighted_train.shape[0])
        fraction_above_50_validate.append((p_weighted_validate['weighted_overlap'] > 0.5).sum() / p_weighted_validate.shape[0])
    
        # uses validation set
        fraction_above_50_naive.append((p_weighted_validate['weighted_overlap_naive'] > 0.5).sum() / p_weighted_validate.shape[0])


# -

if overall_method == "doubly_stochastic":

    num_alternatives = num_alternatives_doubly_stochastic
    p_weighted_overlap = probability_weighted_overlap(num_alternatives, results, overall_method, k, filter_overlapping,
                                training_ids, validation_ids, overlap_df, map_match_stats)

    t_color = 'goldenrod'
    val_color = 'darkgreen'
    naive_color = 'deepskyblue'
    fig, axs = plt.subplots(2,2, figsize = (8,7))

    bins = np.arange(-0.05,1.05, 0.05)
    counts, bins = np.histogram(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        training_ids['section_id'])]['weighted_overlap'], 
            bins = bins)
    axs[1,0].plot(bins[1:][::-1], np.cumsum(counts[::-1]) / np.sum(counts), linestyle = '--', 
                  label = 'Training data',
                 color = t_color)
    
    counts, bins = np.histogram(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        validation_ids['section_id'])]['weighted_overlap'], 
            bins = bins)
    axs[1,0].plot(bins[1:][::-1], np.cumsum(counts[::-1]) / np.sum(counts), 
                  color = val_color,  label = 'Validation data' )
    
    counts, bins = np.histogram(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        validation_ids['section_id'])]['weighted_overlap_naive'], bins = bins)
    axs[1,0].plot(bins[1:][::-1], np.cumsum(counts[::-1]) / np.sum(counts),
                  color = naive_color, linestyle = ':',label = 'Naive equal probability' )
    
    axs[1,0].legend()
    
    axs[1,0].set_xlim(0,1)
    axs[1,0].set_ylim(0,1)
    
    axs[1,0].set_ylabel("Fraction of trips above\nprobability-weighted overlap threshold")
    axs[1,0].set_xlabel("Probability-weighted overlap")
    
    
    axs[0,0].hist(p_weighted_overlap[p_weighted_overlap['section_id'].isin(training_ids['section_id'])]['weighted_overlap'], 
            bins = np.arange(0,1.1, 0.05), alpha = 0.3, density = True, label = "Training data",
                 color = t_color)
    axs[0,0].hist(p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['weighted_overlap'], 
            bins = np.arange(0,1.1, 0.05), alpha = 0.3, density = True, label = "Validation data",
                 color = val_color)
    
    axs[0,0].hist(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        validation_ids['section_id'])]['weighted_overlap_naive'], 
            bins = np.arange(0,1.1, 0.05), alpha = 0.3, density = True, 
                  color = naive_color, label = "Naive equal probability")
    
    
    axs[0,0].legend()
    
    axs[0,0].set_xlim(0,1)
    
    axs[0,0].set_ylabel("Number of trips (normalized)")
    #axs[0,0].set_xlabel("Probability-weighted overlap")
    
    
    axs[0,1].plot(np.arange(22, 132, 10), fraction_higher_train, marker = 'o', 
                  color = t_color, linestyle = '--', label = "Training data")
    axs[0,1].plot(np.arange(22, 132, 10), fraction_higher_validate, marker = 'o', 
                  color = val_color, label = "Validation data")
    
    axs[0,1].set_ylabel("Fraction of trips with probability-\nweighted overlap higher than naive\nprobability-weighted overlap")
    #axs[0,1].set_xlabel("Maximum choice set size used for prediction")
    
    axs[0,1].legend()
    
    axs[1,1].plot(np.arange(22, 132, 10), fraction_above_50_train, marker = 'o', 
                  color = t_color, linestyle = '--', label = 'Training data')
    axs[1,1].plot(np.arange(22, 132, 10), fraction_above_50_validate, marker = 'o', 
                  color = val_color,  label = 'Validation data')
    axs[1,1].plot(np.arange(22, 132, 10), fraction_above_50_naive, marker = 'o', 
                  color = naive_color, linestyle = ':', label = 'Naive equal probability')
    
    axs[1,1].set_ylabel("Fraction of trips above\n50% probability-weighted overlap")
    axs[1,1].set_xlabel("Maximum choice set size used for prediction")
    
    axs[1,1].legend()
    
    axs[0,0].set_title("A", fontsize = 14, loc = 'left')
    axs[0,1].set_title("B", fontsize = 14, loc = 'left')
    axs[1,0].set_title("C", fontsize = 14, loc = 'left')
    axs[1,1].set_title("D", fontsize = 14, loc = 'left')
    
    plt.tight_layout()
    
    plt.savefig("probability_weighted_overlap_{}_alts_{}_k_{}_detour_{}_fraction_{}{}.pdf".format(num_alternatives, 
                                                                overall_method, k, detour_threshold, fraction, suffix))

if overall_method == "doubly_stochastic":
    num_alternatives = num_alternatives_doubly_stochastic
    p_weighted_overlap = probability_weighted_overlap(num_alternatives, results, overall_method, k, filter_overlapping,
                                training_ids, validation_ids, overlap_df, map_match_stats)
    p_weighted_overlap.to_csv("p_weighted_overlap_{}.csv".format(fn[30:]), index = None)
    print((p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['weighted_overlap'] > 0.5).sum() 
         / p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])].shape[0])

# Save overlap for individual routes to file as well

trip_metrics = calculate_utility(num_alternatives_doubly_stochastic, results, overall_method, k, filter_overlapping,
                     training_ids, validation_ids, map_match_stats)

trip_metrics.merge(overlap_df[['section_id', 'path_id', 'detour_ratio', 'fraction_overlap']], 
                   on = ['section_id', 'path_id'], how = 'left').to_csv("trip_metrics_with_utility_{}.csv".format(fn[30:]), index = None)

# ### Path labeling

if overall_method == "deterministic":
    num_alternatives = num_alternatives_deterministic
    p_weighted_overlap = probability_weighted_overlap(num_alternatives, results, overall_method, k, filter_overlapping,
                                training_ids, validation_ids, overlap_df, map_match_stats)
    p_weighted_overlap.to_csv("p_weighted_overlap_{}.csv".format(fn[30:]), index = None)
    print((p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['weighted_overlap'] > 0.5).sum() 
         / p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])].shape[0])

if overall_method == "deterministic":
    fig, axs = plt.subplots(1,2, figsize = (8,4))
    
    axs[0].hist(p_weighted_overlap[p_weighted_overlap['section_id'].isin(training_ids['section_id'])]['weighted_overlap'], 
            bins = np.arange(0,1.1, 0.05), alpha = 0.3, density = True, label = "Training data")
    axs[0].hist(p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['weighted_overlap'], 
            bins = np.arange(0,1.1, 0.05), alpha = 0.3, density = True, label = "Validation data")
    
    axs[0].hist(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        validation_ids['section_id'])]['weighted_overlap_naive'], 
            bins = np.arange(0,1.1, 0.05), alpha = 0.3, density = True, label = "Naive equal probability")
    
    
    axs[0].legend()
    
    axs[0].set_xlim(0,1)
    
    axs[0].set_ylabel("Number of trips (normalized)")
    axs[0].set_xlabel("Probability-weighted overlap")
    
    bins = np.arange(-0.05,1.05, 0.05)
    counts, bins = np.histogram(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        training_ids['section_id'])]['weighted_overlap'], 
            bins = bins)
    axs[1].plot(bins[1:][::-1], np.cumsum(counts[::-1]) / np.sum(counts), label = 'Training data' )
    
    counts, bins = np.histogram(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        validation_ids['section_id'])]['weighted_overlap'], 
            bins = bins)
    axs[1].plot(bins[1:][::-1], np.cumsum(counts[::-1]) / np.sum(counts), label = 'Validation data' )
    
    counts, bins = np.histogram(p_weighted_overlap[p_weighted_overlap['section_id'].isin(
        validation_ids['section_id'])]['weighted_overlap_naive'], bins = bins)
    axs[1].plot(bins[1:][::-1], np.cumsum(counts[::-1]) / np.sum(counts), label = 'Naive equal probability' )
    
    axs[1].legend()
    
    axs[1].set_xlim(0,1)
    axs[1].set_ylim(0,1)
    
    axs[1].set_ylabel("Fraction of trips above\nprobability-weighted overlap threshold")
    axs[1].set_xlabel("Probability-weighted overlap")
    
    plt.tight_layout()
    
    plt.savefig("probability_weighted_overlap_{}_alts_{}_k_{}_detour_{}_fraction_{}{}.pdf".format(num_alternatives, 
                                                                overall_method, k, detour_threshold, fraction, suffix))

# ## Parameter-space prediction
#
# How similar in stats is the observed trip and the highest-probability trip? Thinking about mode choice, we want some "bike-friendliness" estimate between origin-destination pairs. How can we estimate something like that?
#
# From Eric: compute mean absolute squared error for attributes, something like
#
# $$M = \frac{1}{n} \sum_{i=1,n} |\bar{X_l} - X_i| $$
#
# where 
#
# $X_i = $ observed value of attribute $X$ for observed route $i$ (trip length, LTS1 distance, etc), 
#
# $\bar{X_l} = \sum_{r=1,R_i} P_{ir}X_{ir}$
#
# where 
#
# $X_{ir} = $ value of attribute $X$ for the $r^{th}$ choice set route for observation $i$
#
# $P_{ir}$ is the probability of route $r$ in choice situation $i$ 
#
# $R_i$ is the size of the choice set for observation $i$ 
#
# First compute $|\bar{X_l} - X_i|$ for each trip and look at the distribution, then take the average across all trips as Eric described.
#
#
# Alternate fractional version: normalize to the parameter value
#
# $$M = \frac{1}{n}\sum_{i=1,n} \frac{|\bar{X_l} - X_i|}{X_i} $$
#

# based on the attributes used in the model
if road_class == True:
    column_list = ['path_length_m', 'arterial_no_infra', 'arterial_w_lane_len', 
                   'arterial_w_track_len', 'collector_w_infra', 
                   'collector_no_infra', 'local_road_len', 
                   'trail_length_m', 'avg_vehicle_speed',
                'stress_straight', 'total_turns', 'wrong_way_length_m', 
                  'shaded_len',
                  'grade_0_2',
               'grade_2_5', 'grade_over_5', 'grade_neg_0_2',
               'grade_neg_2_5', 'grade_over_neg_5',
                   'greenspace',
               'neighbourhood', 'mixeduse', 'employment']
else:
    column_list = ['path_length_m', 'lts1', 'lts2', 'lts3', 'lts4', 
                  'stress_straight', 'total_turns', 'wrong_way_length_m', 
                  'shaded_len',
                  'grade_0_2',
           'grade_2_5', 'grade_over_5', 'grade_neg_0_2',
           'grade_neg_2_5', 'grade_over_neg_5',
                   'greenspace',
           'neighbourhood', 'mixeduse', 'employment' ]

column_labels = {'path_length_m':'Total distance', 'avg_vehicle_speed':'Vehicle speed (km/h)', 
                 'arterial_no_infra':'Major road w/o bike infrastructure',
                 'arterial_w_lane_len':'Major road w/ bike lane',
                 'arterial_w_track_len':'Major road w/ cycle track',
                 'collector_w_infra':'Medium road w/ bike infrastructure',
                 'collector_no_infra':'Medium road w/o bike infrastructure', 
                 'local_road_len':'Local road',
                 'trail_length_m':'Trail',
                 'stress_straight':'# high-stress straight movements', 
              'lts1':'LTS 1 distance', 'lts2':'LTS 2 distance', 
                 'lts3':'LTS 3 distance', 'lts4':'LTS 4 distance',
              'grade_0_2':'Grade 0% to 2%',
       'grade_2_5':'Grade 2% to 5%', 'grade_over_5':'Grade over 5%', 
                 'grade_neg_0_2':'Grade -2% to 0%',
       'grade_neg_2_5':'Grade -5% to -2%', 'grade_over_neg_5':'Grade under -5%',
              'shaded_len':'Shaded length', 'greenspace':'Green space adjacent',
       'neighbourhood':'Neighbourhood', 'mixeduse':'Mixed use', 
                 'employment':'Employment', 'total_turns':'Total turns', 
                 'wrong_way_length_m':'Wrong-way distance'}

column_units = {'path_length_m':'m', 
                'arterial_no_infra':'m',
                'arterial_w_lane_len':'m',
                'arterial_w_track_len':'m',
                'collector_w_infra':'m',
                'collector_no_infra':'m',
                'local_road_len':'m',
                'trail_length_m':'m',
                'avg_vehicle_speed':'km/h', 
                 'stress_straight':'#', 
              'lts1':'m', 'lts2':'m', 
                 'lts3':'m', 'lts4':'m',
              'grade_0_2':'m',
       'grade_2_5':'m', 'grade_over_5':'m', 
                 'grade_neg_0_2':'m',
       'grade_neg_2_5':'m', 'grade_over_neg_5':'m',
              'shaded_len':'m', 'greenspace':'m',
       'neighbourhood':'m', 'mixeduse':'m', 
                 'employment':'m', 'total_turns':'#', 
                 'wrong_way_length_m':'m'}

if overall_method == "deterministic":
    num_alternatives = num_alternatives_deterministic
elif overall_method == "doubly_stochastic":
    num_alternatives = num_alternatives_doubly_stochastic
trip_metrics = calculate_utility(num_alternatives, results, overall_method, k, filter_overlapping,
                     training_ids, validation_ids, map_match_stats)

choice_set_sizes = trip_metrics.groupby('section_id')['path_id'].count().reset_index()
# naive probability: 1/choice set size for each trip
choice_set_sizes['p_route_naive'] = 1/choice_set_sizes['path_id']

# add naive probability
trip_metrics = trip_metrics.merge(choice_set_sizes[['section_id', 'p_route_naive']])

summary_df = pd.DataFrame()
for col in column_list:
    trip_metrics['temp'] = trip_metrics[col]*trip_metrics['p_route']
    trip_metrics['temp_naive'] = trip_metrics[col]*trip_metrics['p_route_naive']

    x_bar = trip_metrics.groupby('section_id')[['temp', 'temp_naive']].sum().reset_index()
    x_bar = x_bar.merge(trip_metrics[trip_metrics['path_id'] == trip_metrics['path_id'].max()][['section_id', col]])

    summary_df['section_id'] = x_bar['section_id']
    summary_df['diff_{}'.format(col)] = np.abs(x_bar['temp'] - x_bar[col])
    summary_df['diff_naive_{}'.format(col)] = np.abs(x_bar['temp_naive'] - x_bar[col])

    summary_df['diff_{}_frac'.format(col)] = np.abs(x_bar['temp'] - x_bar[col])/x_bar[col]
    summary_df['diff_naive_{}_frac'.format(col)] = np.abs(x_bar['temp_naive'] - x_bar[col]) / x_bar[col]

# Problem with the fraction is what to do when the observed value is 0, then you get an infinity. This can't happen for total distance, but can happen for any other parameter. Currently I am ignoring those, but that seems wrong. Perhaps we could make the denominator $\bar{X_l}$ instead, but that would seem to reward cases where $\bar{X_l}$ is high?

summary_df_train = summary_df[summary_df['section_id'].isin(training_ids['section_id'])]
summary_df_test = summary_df[summary_df['section_id'].isin(validation_ids['section_id'])]

assert summary_df_test.shape[0] + summary_df_train.shape[0] == summary_df.shape[0]

summary_df_table = summary_df_test.drop(columns = 'section_id').mean().reset_index().iloc[::2]
summary_df_table['Naive'] = summary_df_test.drop(columns = 'section_id').mean().reset_index().iloc[1::2][0].values
summary_df_table['col'] = summary_df_table['index'].str.split('diff_', expand = True)[1]
summary_df_table['label'] = summary_df_table['col'].map(column_labels)
summary_df_table['unit'] = summary_df_table['col'].map(column_units)
summary_df_table = summary_df_table.rename(columns = {0:'Model'})

# What should the normalization be here? Divide the error by the mean value across observed trips maybe?

summary_df_table_plot = summary_df_table[~summary_df_table['index'].str.contains('frac')]

# split to compare like units
summary_df_table_plot1 = summary_df_table_plot[summary_df_table_plot['unit'] == 'm']
summary_df_table_plot2 = summary_df_table_plot[summary_df_table_plot['unit'] != 'm']

summary_df_table_plot.to_csv("mean_error_{}.csv".format(fn[30:]), index = None)

# +
if road_class == True:
    fig_height = 6.5
else:
    fig_height = 6
fig, axs = plt.subplots(2,1, figsize = (8,fig_height), 
                        gridspec_kw = {'height_ratios': [summary_df_table_plot1.shape[0],
                                                         summary_df_table_plot2.shape[0]]})

axs[0].scatter(summary_df_table_plot1['Model'], summary_df_table_plot1['label'], alpha = 0.7, label = "Fitted model")
axs[0].scatter(summary_df_table_plot1['Naive'], summary_df_table_plot1['label'], alpha = 0.7,label = "Naive model")

for i, row in summary_df_table_plot1.reset_index().iterrows():
    axs[0].plot([row['Model'], row['Naive']], [i,i], color = 'k', alpha = 0.5, zorder = 0)

axs[1].scatter(summary_df_table_plot2['Model'], summary_df_table_plot2['label'], alpha = 0.7,label = "Fitted model")
axs[1].scatter(summary_df_table_plot2['Naive'], summary_df_table_plot2['label'], alpha = 0.7, label = "Naive model")

for i, row in summary_df_table_plot2.reset_index().iterrows():
    axs[1].plot([row['Model'], row['Naive']], [i,i], color = 'k', alpha = 0.5, zorder = 0)

axs[0].set_ylim(-0.8, summary_df_table_plot1.shape[0]-0.2)
axs[1].set_ylim(-0.8, summary_df_table_plot2.shape[0]-0.2)

axs[0].legend()

axs[0].set_xlabel("Probability-weighted mean error between choice set and observed (m)")
axs[1].set_xlabel("Probability-weighted mean error between\nchoice set and observed (# or km/h)")

if overall_method == "doubly_stochastic":
    axs[0].set_xlim(0, 540)
    axs[1].set_xlim(0, 5)
else:
    axs[0].set_xlim(0, 700)
    axs[1].set_xlim(0, 4.5)

axs[0].legend()

plt.tight_layout()

plt.savefig("probability_weighted_mean_error_test_set_{}_alts_{}_k_{}_detour_{}_fraction_{}{}.pdf".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, suffix), dpi = 300)
plt.savefig("probability_weighted_mean_error_test_set_{}_alts_{}_k_{}_detour_{}_fraction_{}{}.pdf".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, suffix))
# -

p_weighted_overlap = p_weighted_overlap.merge(map_match_stats, left_on = 'section_id', right_on = 'section_id2', how = 'left')

# Generally, higher detour ratio means lower overlap (makes sense - harder to predict)

# From a choice set perspective, high overlap with the observed trip is *good* actually! So maybe we shouldn't put too much stock in the comparison with naive? Think about this a bit - low p-weighted overlap in cases where many choice set options overlap the observed? 

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.scatter(p_weighted_overlap[p_weighted_overlap['section_id'].isin(training_ids['section_id'])]['detour_ratio'],
           p_weighted_overlap[p_weighted_overlap['section_id'].isin(training_ids['section_id'])]['weighted_overlap'], s = 10, alpha = 0.2,
          label = "Training data")

ax.scatter(p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['detour_ratio'],
           p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['weighted_overlap'], s = 10, alpha = 0.2,
          label = "Validation data")

ax.set_xlabel("Detour ratio")
ax.set_ylabel("Probability-weighted overlap")

ax.set_ylim(0,1)
ax.set_xlim(1, 1.36)

ax.legend()


plt.tight_layout()

plt.savefig("probability_weighted_overlap_vs_detour_{}_alts_{}_k_{}_detour_{}_fraction_{}{}.pdf".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, suffix))
# -

p_weighted_overlap['ratio'] = p_weighted_overlap['weighted_overlap'] / p_weighted_overlap['weighted_overlap_naive']

# +
fig, ax = plt.subplots(figsize = (5,4))

ax.scatter(p_weighted_overlap[p_weighted_overlap['section_id'].isin(training_ids['section_id'])]['detour_ratio'],
           p_weighted_overlap[p_weighted_overlap['section_id'].isin(training_ids['section_id'])]['ratio'], s = 10, alpha = 0.2,
          label = "Training data")

ax.scatter(p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['detour_ratio'],
           p_weighted_overlap[p_weighted_overlap['section_id'].isin(validation_ids['section_id'])]['ratio'], s = 10, alpha = 0.2,
          label = "Validation data")

ax.set_xlabel("Detour ratio")
ax.set_ylabel("Probability-weighted overlap")

ax.set_yscale('log')

plt.tight_layout()

plt.savefig("probability_weighted_overlap_ratio_vs_detour_{}_alts_{}_k_{}_detour_{}_fraction_{}{}.pdf".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, suffix))
# -

# ### Examples of high and low probability-weighted overlap

num_alternatives = 32

p_weighted_overlap = probability_weighted_overlap(num_alternatives, results, overall_method, k, filter_overlapping,
                                training_ids, validation_ids, overlap_df, map_match_stats)

p_weighted_overlap['ratio'] = p_weighted_overlap['weighted_overlap'] / p_weighted_overlap['weighted_overlap_naive']

candidates = p_weighted_overlap[(p_weighted_overlap['ratio'] >=1) 
                                & (p_weighted_overlap['weighted_overlap'] > 0.7)]

candidates2 = trip_metrics[(trip_metrics['section_id'].isin(candidates['section_id']))
            & (trip_metrics['path_id'] == trip_metrics['path_id'].max())
            & (trip_metrics['path_length_m'] > 7000)]

candidates2 = candidates2.merge(candidates, on = 'section_id', how = 'left')[['section_id', 'path_length_m', 
                                                                'trail_length_m', 'weighted_overlap', 
                                                               'weighted_overlap_naive']].merge(map_match_stats,
                                                                                       left_on = 'section_id', 
                                                                                        right_on = 'section_id2', 
                                                                                                how = 'left').sort_values(by = 'detour_ratio')

# now for "bad" matches: the "good" match is 8 km long
candidates = p_weighted_overlap[(p_weighted_overlap['ratio'] <1) 
                                & (p_weighted_overlap['weighted_overlap'] <0.4)]

candidates2 = trip_metrics[(trip_metrics['section_id'].isin(candidates['section_id']))
            & (trip_metrics['path_id'] == trip_metrics['path_id'].max())
            & (trip_metrics['path_length_m'] > 7000) 
            & (trip_metrics['path_length_m'] < 9000)]

candidates2 = candidates2.merge(candidates, on = 'section_id', how = 'left')[['section_id', 'path_length_m', 
                                                                'trail_length_m', 'weighted_overlap', 
                                                               'weighted_overlap_naive']].merge(map_match_stats,
                                                                                       left_on = 'section_id', 
                                                                                        right_on = 'section_id2', 
                                                                                                how = 'left').sort_values(by = 'path_length_m')
