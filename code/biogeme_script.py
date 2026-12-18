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

import biogeme.biogeme as bio
from biogeme import models
from biogeme.expressions import Beta, Variable
import pandas as pd
import biogeme.database as db
import numpy as np

import datetime

import argparse
# -

parser = argparse.ArgumentParser()
parser.add_argument('--n', type=int, help='number of alternatives in the choice set')
parser.add_argument('--k', type=int, help='max size of choice set')
parser.add_argument('--detour', type=float, help='detour ratio to filter')
parser.add_argument('--roadclass', type=bool, help='whether to use road class or LTS')
args = parser.parse_args()

# run experiment
num_alternatives = args.n
k = args.k
detour_threshold = args.detour
road_class = args.roadclass

# parameters
overall_method = "doubly_stochastic"
#overall_method = "deterministic"
filter_overlapping = False
similarity_threshold = 1
fraction = False # whether to convert variables to fraction
vod = False # whether to estimate in VOD space

date = datetime.datetime.today().strftime('%Y-%m-%d')

# +
if fraction == True:
    suffix = "_frac"
else:
    suffix = ""

if filter_overlapping == True:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_fraction_{}_filtered_{}_{}_percent.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, filter_overlapping,
                                                            int(similarity_threshold*100))
else:
    save_fn = "data/pivoted_trip_metrics_{}_alts_{}_k_{}_detour_{}_filtered_{}.csv".format(num_alternatives, 
                                                            overall_method, k, detour_threshold, fraction, filter_overlapping)


df_full = pd.read_csv(save_fn)
df_full = df_full.copy()

# +
# the first time this is run, create a train-test split, then use the same train-test split for all runs
use_existing_split = True

if use_existing_split == True:
    training_ids = pd.read_csv("train_trip_ids.csv")
    test_ids = pd.read_csv("test_trip_ids.csv")

else: # do train-validate-test split
    data_gdf = pd.read_csv("data/trips_bike_score_filtered.csv")

    section_ids = data_gdf[['section_id2', 'user_uuid']].drop_duplicates()
    section_ids = section_ids.rename(columns = {'section_id2':'section_id'})

    # subset to only those present after filtering
    section_ids = section_ids[section_ids['section_id'].isin(df_full['section_id'])].reset_index()
    section_ids['trip_id'] = section_ids.index # trip ID for biogeme

    # train-test split
    train_fraction = 0.85
    test_fraction = 0.15
    
    num_train = int(round(len(section_ids) * train_fraction))
    num_test = int(round(len(section_ids) * test_fraction))

    # want to split so that individual users are not split between groups - this would lead to data leakage. 
    # find a random partition of users so that the groups are the right size
    trips_per_user = section_ids.groupby('user_uuid')['trip_id'].count().reset_index()

    rng = np.random.default_rng(seed=335)
    indices = rng.permutation(len(trips_per_user))
    # shuffle users to random order, split into train and test by user 
    train_users = trips_per_user.iloc[indices][np.cumsum(trips_per_user.iloc[indices]['trip_id']) <= num_train]
    test_users = trips_per_user.iloc[indices][~(np.cumsum(trips_per_user.iloc[indices]['trip_id']) <= num_train)]
    # all data accounted for
    assert len(train_users) + len(test_users) == len(trips_per_user)
    training_ids = section_ids[section_ids['user_uuid'].isin(train_users['user_uuid'])]
    test_ids = section_ids[section_ids['user_uuid'].isin(test_users['user_uuid'])]

    training_ids[['section_id', 'user_uuid', 'trip_id']].to_csv("train_trip_ids.csv", index = None)
    test_ids[['section_id', 'user_uuid', 'trip_id']].to_csv("test_trip_ids.csv", index = None)
# -

df = training_ids[['section_id', 'trip_id']].merge(df_full, on = 'section_id', how = 'left').drop(columns = 'section_id')
df = df[~np.all(df.iloc[:, 1:].isna(), axis = 1)]

pd.options.display.float_format = "{:,.3f}".format

# get the last alternative
if num_alternatives<100:
    num_alternatives = int(df.iloc[:, -1].name[3:5])
else:
    num_alternatives = int(df.iloc[:, -1].name[3:6])

# Load the data into a Biogeme database
df['Observed'] = num_alternatives # the last one is the observed trip

# fill NANs in availability columns with 0
df[df.columns[df.columns.str.contains('availability')]] = df[df.columns[df.columns.str.contains('availability')]].fillna(0)

# confirm that NaN values in an attribute map to 0 availability
for i in range(1, num_alternatives + 1):
    assert np.all(df['alt{}_path_length_km'.format(i)].isna() == (df['alt{}_availability'.format(i)] == 0))

df = df.fillna(0)

if vod == True:
    vod_suffix = "_vod_True"
else:
    vod_suffix = ""

# +
database = db.Database('route_choice_data', df)

# # Define the variables for each alternative
TOTAL_DISTANCE = {i: Variable(f'alt{i}_path_length_km') for i in range(1, 1+num_alternatives)}
LEFT_TURNS = {i: Variable(f'alt{i}_left_turns{suffix}') for i in range(1, 1+num_alternatives)}
RIGHT_TURNS = {i: Variable(f'alt{i}_right_turns{suffix}') for i in range(1, 1+num_alternatives)}
TOTAL_TURNS = {i: Variable(f'alt{i}_total_turns{suffix}') for i in range(1, 1+num_alternatives)}
SIGNALED_LEFT_TURNS = {i: Variable(f'alt{i}_left_control{suffix}') for i in range(1, 1+num_alternatives)}
UNSIGNALED_LEFT_TURNS = {i: Variable(f'alt{i}_left_nosignal{suffix}') for i in range(1, 1+num_alternatives)}
HIGHSTRESS_STRAIGHT = {i: Variable(f'alt{i}_stress_straight{suffix}') for i in range(1, 1+num_alternatives)}
#TURNS_PER_KM = {i: Variable(f'alt{i}_turns_per_km') for i in range(1, 1+num_alternatives)}
#TOTAL_SIGNALS = {i: Variable(f'alt{i}_total_signals') for i in range(1, 1+num_alternatives)}
#ANY_INFRA = {i: Variable(f'alt{i}_any_infra_distance_frac') for i in range(1, 1+num_alternatives)}
BIKE_LANE = {i: Variable(f'alt{i}_bike_lane_length_km{suffix}') for i in range(1, 1+num_alternatives)}
CYCLE_TRACK = {i: Variable(f'alt{i}_cycle_track_length_km{suffix}') for i in range(1, 1+num_alternatives)}
MU_TRAIL = {i: Variable(f'alt{i}_trail_length_km{suffix}') for i in range(1, 1+num_alternatives)}
LOCAL = {i: Variable(f'alt{i}_local_road_len{suffix}') for i in range(1, 1+num_alternatives)}
COLLECTOR = {i: Variable(f'alt{i}_collector_len{suffix}') for i in range(1, 1+num_alternatives)}
ARTERIAL = {i: Variable(f'alt{i}_arterial_len{suffix}') for i in range(1, 1+num_alternatives)}  
LOCAL_W_INFRA = {i: Variable(f'alt{i}_local_w_infra_len{suffix}') for i in range(1, 1+num_alternatives)}
COLLECTOR_W_TRACK = {i: Variable(f'alt{i}_collector_w_track_len{suffix}') for i in range(1, 1+num_alternatives)}
COLLECTOR_W_LANE = {i: Variable(f'alt{i}_collector_w_lane_len{suffix}') for i in range(1, 1+num_alternatives)}
COLLECTOR_W_INFRA = {i: Variable(f'alt{i}_collector_w_infra_len{suffix}') for i in range(1, 1+num_alternatives)}
ARTERIAL_W_TRACK = {i: Variable(f'alt{i}_arterial_w_track_len{suffix}') for i in range(1, 1+num_alternatives)}
ARTERIAL_W_LANE = {i: Variable(f'alt{i}_arterial_w_lane_len{suffix}') for i in range(1, 1+num_alternatives)}
ARTERIAL_NO_INFRA = {i: Variable(f'alt{i}_arterial_no_infra{suffix}') for i in range(1, 1+num_alternatives)}
COLLECTOR_NO_INFRA = {i: Variable(f'alt{i}_collector_no_infra{suffix}') for i in range(1, 1+num_alternatives)}
LOCAL_NO_INFRA = {i: Variable(f'alt{i}_local_no_infra{suffix}') for i in range(1, 1+num_alternatives)}
LONGEST_LOWSTRESS = {i: Variable(f'alt{i}_longest_lowstress_component_km{suffix}') for i in range(1, 1+num_alternatives)}
LONGEST_INFRA = {i: Variable(f'alt{i}_longest_infra_component{suffix}') for i in range(1, 1+num_alternatives)}
LTS_1 = {i: Variable(f'alt{i}_lts1{suffix}') for i in range(1, 1+num_alternatives)}
LTS_2 = {i: Variable(f'alt{i}_lts2{suffix}') for i in range(1, 1+num_alternatives)}
LTS_3 = {i: Variable(f'alt{i}_lts3{suffix}') for i in range(1, 1+num_alternatives)}
LTS_4 = {i: Variable(f'alt{i}_lts4{suffix}') for i in range(1, 1+num_alternatives)}
#LOW_STRESS = {i: Variable(f'alt{i}_low_stress_frac') for i in range(1, 1+num_alternatives)}
#HIGH_STRESS = {i: Variable(f'alt{i}_high_stress_frac') for i in range(1, 1+num_alternatives)}
#'greenspace', 'neighbourhood', 'mixeduse', 'employment', 'shaded_len', 'lighted_len',
TOTAL_NATUR_DISTANCE = {i: Variable(f'alt{i}_greenspace{suffix}') for i in range(1, 1+num_alternatives)}
TOTAL_NEIGH_DISTANCE = {i: Variable(f'alt{i}_neighbourhood{suffix}') for i in range(1, 1+num_alternatives)}
TOTAL_MIXED_DISTANCE = {i: Variable(f'alt{i}_mixeduse{suffix}') for i in range(1, 1+num_alternatives)}
TOTAL_EMPLO_DISTANCE = {i: Variable(f'alt{i}_employment{suffix}') for i in range(1, 1+num_alternatives)}
AVG_SPEED = {i: Variable(f'alt{i}_avg_vehicle_speed') for i in range(1, 1+num_alternatives)}
WRONGWAY_DISTANCE = {i: Variable(f'alt{i}_wrong_way_length_km{suffix}') for i in range(1, 1+num_alternatives)}
SHADED_DISTANCE = {i: Variable(f'alt{i}_shaded_len{suffix}') for i in range(1, 1+num_alternatives)}
POS_0_2 = {i: Variable(f'alt{i}_grade_0_2{suffix}') for i in range(1, 1+num_alternatives)}
POS_2_5 = {i: Variable(f'alt{i}_grade_2_5{suffix}') for i in range(1, 1+num_alternatives)}
POS_5_10 = {i: Variable(f'alt{i}_grade_5_10{suffix}') for i in range(1, 1+num_alternatives)}
POS_OVER_5 = {i: Variable(f'alt{i}_grade_over_5{suffix}') for i in range(1, 1+num_alternatives)}
POS_OVER_10 = {i: Variable(f'alt{i}_grade_over_10{suffix}') for i in range(1, 1+num_alternatives)}
NEG_0_2 = {i: Variable(f'alt{i}_grade_neg_0_2{suffix}') for i in range(1, 1+num_alternatives)}
NEG_2_5 = {i: Variable(f'alt{i}_grade_neg_2_5{suffix}') for i in range(1, 1+num_alternatives)}
NEG_5_10 = {i: Variable(f'alt{i}_grade_neg_5_10{suffix}') for i in range(1, 1+num_alternatives)}
NEG_OVER_5 = {i: Variable(f'alt{i}_grade_over_neg_5{suffix}') for i in range(1, 1+num_alternatives)}
NEG_OVER_10 = {i: Variable(f'alt{i}_grade_over_neg_10{suffix}') for i in range(1, 1+num_alternatives)}
UPHILL = {i: Variable(f'alt{i}_uphill_elev_sum{suffix}') for i in range(1, 1+num_alternatives)} 
PATH_SIZE_LOGIT = {i: Variable(f'alt{i}_path_size_logit') for i in range(1, 1+num_alternatives)} # bovy et al
PATH_SIZE = {i: Variable(f'alt{i}_path_size') for i in range(1, 1+num_alternatives)} # standard path size

OBSERVED = Variable('Observed')

# # Define the parameters to be estimated
# # name, default, lower and upper bounds, indicator (estimated 0 or not 1)
B_DISTANCE = Beta('B_distance', -1, None, None, 1)
B_DISTANCE_PREF = Beta('B_distance_pref', 0, None, None, 0)
B_LTS_DISTANCE = Beta('B_lts_distance', 0, None, None, 0)
B_LEFT_TURNS = Beta('B_left_turns', 0, None, None, 0)
B_RIGHT_TURNS = Beta('B_right_turns', 0, None, None, 0)
B_TOTAL_TURNS = Beta('B_total_turns', 0, None, None, 0)
B_SIGNALED_LEFT_TURNS = Beta('B_signaled_left_turns', 0, None, None, 0)
B_UNSIGNALED_LEFT_TURNS = Beta('B_unsignaled_left_turns', 0, None, None, 0)
B_HIGHSTRESS_STRAIGHT = Beta('B_highstress_straight', 0, None, None, 0)
#B_TURNS_PER_KM = Beta('B_turns_per_km', 0, None, None, 0)
#B_TOTAL_SIGNALS = Beta('B_total_signals', 0, None, None, 0)
#B_ANY_INFRA = Beta('B_any_infra', 0, None, None, 0)
B_BIKE_LANE = Beta('B_bike_lane', 0, None, None, 0)
B_CYCLE_TRACK = Beta('B_cycle_track', 0, None, None, 0)
B_MU_TRAIL = Beta('B_mu_trail', 0, None, None, 0)
B_LONGEST_INFRA = Beta('B_longest_infra', 0, None, None, 0)
B_LONGEST_LOWSTRESS = Beta('B_longest_lowstress', 0, None, None, 0)

# these three more or less cover the entire length, so might need to fix value of one
B_LOCAL = Beta('B_local', 0, None, None, 0) # fix to 0 as the reference value
B_COLLECTOR = Beta('B_collector', 0, None, None, 0)
B_ARTERIAL = Beta('B_arterial', 0, None, None, 0)

B_LOCAL_INFRA = Beta('B_local_infra', 0, None, None, 0) 
B_COLLECTOR_LANE = Beta('B_collector_lane', 0, None, None, 0)
B_COLLECTOR_TRACK = Beta('B_collector_track', 0, None, None, 0)
B_COLLECTOR_INFRA = Beta('B_collector_infra', 0, None, None, 0)
B_ARTERIAL_LANE = Beta('B_arterial_lane', 0, None, None, 0)
B_ARTERIAL_TRACK = Beta('B_arterial_track', 0, None, None, 0) 
B_LOCAL_NO_INFRA = Beta('B_local_no_infra', 0, None, None, 0) 
B_COLLECTOR_NO_INFRA = Beta('B_collector_no_infra', 0, None, None, 0) 
B_ARTERIAL_NO_INFRA = Beta('B_arterial_no_infra', 0, None, None, 1) # fix to 0 as the reference value

B_LTS_1 = Beta('B_lts_1', 0, None, None, 0) # fix this parameter to 0 as the reference value
B_LTS_2 = Beta('B_lts_2', 0, None, None, 0)
B_LTS_3 = Beta('B_lts_3', 0, None, None, 1)
B_LTS_4 = Beta('B_lts_4', 0, None, None, 0)
B_LTS1_class = Beta('B_lts1_class', 0, None, None, 0)
#B_LOW_STRESS = Beta('B_low_stress', 0, None, None, 0)
#B_HIGH_STRESS = Beta('B_high_stress', 0, None, None, 0)
B_TOTAL_NATUR_DISTANCE = Beta('B_total_natur_distance', 0, None, None, 0)
B_TOTAL_NEIGH_DISTANCE = Beta('B_total_neigh_distance', 0, None, None, 1)
B_TOTAL_MIXED_DISTANCE = Beta('B_total_mixed_distance', 0, None, None, 0)
B_TOTAL_EMPLO_DISTANCE = Beta('B_total_emplo_distance', 0, None, None, 0)
B_AVG_SPEED = Beta('B_avg_speed', 0, None, None, 0) # average vehicle speed on route, 0 for trail
B_WRONGWAY_DISTANCE = Beta('B_wrongway_distance', 0, None, None, 0)
B_SHADED_DISTANCE = Beta('B_shaded_distance', 0, None, None, 0)
B_POS_0_2 = Beta('B_pos_0_2', 0, None, None, 0) 
B_POS_2_5 = Beta('B_pos_2_5', 0, None, None, 0) 
B_POS_5_10 = Beta('B_pos_5_10', 0, None, None, 0)
B_POS_OVER_10 = Beta('B_pos_over_10', 0, None, None, 0)
B_POS_OVER_5 = Beta('B_pos_over_5', 0, None, None, 0)
B_NEG_0_2 = Beta('B_neg_0_2', 0, None, None, 1) # fix to 0 as the reference value
B_NEG_2_5 = Beta('B_neg_2_5', 0, None, None, 0)
B_NEG_5_10 = Beta('B_neg_5_10', 0, None, None, 0)
B_NEG_OVER_10 = Beta('B_neg_over_10', 0, None, None, 0)
B_NEG_OVER_5 = Beta('B_neg_over_5', 0, None, None, 0)
B_UPHILL = Beta('B_uphill', 0, None, None, 0)

B_PATH_SIZE_LOGIT = Beta('B_path_size_logit', 1, None, None, 0) # the PSC factor (-1 or 1 default?)
# this means that the beta value for path size logit is 1, and 0 in the last param spot means it is fitted
# if the last value is 1, its value is fixed, it keeps its default value
B_PATH_SIZE = Beta('B_path_size', 0, None, None, 0) # the PSC factor 

# # Define the utility functions for each alternative - there are currently 21 paths for each model, so 21 alternatives
V = {}

if road_class == True:
    road_class_suffix = "_road_class"
    for i in range(1, 1 + num_alternatives):
        V[i] = (
  
            B_MU_TRAIL * MU_TRAIL[i] + 
            B_LOCAL * LOCAL[i] + 
            B_COLLECTOR_NO_INFRA * COLLECTOR_NO_INFRA[i] +
            B_COLLECTOR_INFRA * COLLECTOR_W_INFRA[i] +
            B_ARTERIAL_NO_INFRA * ARTERIAL_NO_INFRA[i] +
            B_ARTERIAL_TRACK * ARTERIAL_W_TRACK[i]  +
            B_ARTERIAL_LANE * ARTERIAL_W_LANE[i]   +

            #B_LONGEST_INFRA * LONGEST_INFRA[i] +
                         
            B_WRONGWAY_DISTANCE * WRONGWAY_DISTANCE[i]  +
    
            #B_LTS1_class * ARTERIAL[i]*LTS_1[i] +
    
            #B_LOW_STRESS * LOW_STRESS[i] +
            #B_HIGH_STRESS * HIGH_STRESS[i] +
            B_TOTAL_NATUR_DISTANCE * TOTAL_NATUR_DISTANCE[i] +
            B_TOTAL_NEIGH_DISTANCE * TOTAL_NEIGH_DISTANCE[i] +
            B_TOTAL_MIXED_DISTANCE * TOTAL_MIXED_DISTANCE[i] +
            B_TOTAL_EMPLO_DISTANCE * TOTAL_EMPLO_DISTANCE[i] +
    
            B_SHADED_DISTANCE * SHADED_DISTANCE[i] +
    
            # these are also in VOD space               
            B_POS_0_2 * POS_0_2[i] + 
            B_POS_2_5 * POS_2_5[i] + 
            #B_POS_5_10 * POS_5_10[i] +
            #B_POS_OVER_10 * POS_OVER_10[i] +
            B_POS_OVER_5 * POS_OVER_5[i] +
            B_NEG_0_2 * NEG_0_2[i] + 
            B_NEG_2_5 * NEG_2_5[i] + 
            #B_NEG_5_10 * NEG_5_10[i] +
            #B_NEG_OVER_10 * NEG_OVER_10[i]  + 
            B_NEG_OVER_5 * NEG_OVER_5[i]  +
            #B_UPHILL * UPHILL[i] + 
            
            B_AVG_SPEED * AVG_SPEED[i] + 
                           
            #colinear
            #B_LEFT_TURNS * LEFT_TURNS[i] +
            #B_RIGHT_TURNS * RIGHT_TURNS[i] +
            B_TOTAL_TURNS * TOTAL_TURNS[i] + 
            #B_SIGNALED_LEFT_TURNS * SIGNALED_LEFT_TURNS[i] +
            #B_UNSIGNALED_LEFT_TURNS * UNSIGNALED_LEFT_TURNS[i] +
            B_HIGHSTRESS_STRAIGHT * HIGHSTRESS_STRAIGHT[i] +

            # total distance
            B_DISTANCE_PREF *  TOTAL_DISTANCE[i] +
    
            B_PATH_SIZE_LOGIT * PATH_SIZE_LOGIT[i] 
            #B_PATH_SIZE * PATH_SIZE[i]
        )

else:
    road_class_suffix = ""
    for i in range(1, 1 + num_alternatives):
        V[i] = (
    
            B_LTS_1 * LTS_1[i] + 
            B_LTS_2 * LTS_2[i] + 
            B_LTS_3 * LTS_3[i] + 
            B_LTS_4 * LTS_4[i]  +

            #B_LONGEST_LOWSTRESS * LONGEST_LOWSTRESS[i] + 
                         
            B_WRONGWAY_DISTANCE * WRONGWAY_DISTANCE[i]  +
    
            B_TOTAL_NATUR_DISTANCE * TOTAL_NATUR_DISTANCE[i] +
            B_TOTAL_NEIGH_DISTANCE * TOTAL_NEIGH_DISTANCE[i] +
            B_TOTAL_MIXED_DISTANCE * TOTAL_MIXED_DISTANCE[i] +
            B_TOTAL_EMPLO_DISTANCE * TOTAL_EMPLO_DISTANCE[i] +
    
            B_SHADED_DISTANCE * SHADED_DISTANCE[i] +
    
            # these are also in VOD space               
            B_POS_0_2 * POS_0_2[i] + 
            B_POS_2_5 * POS_2_5[i] + 
            #B_POS_5_10 * POS_5_10[i] +
            #B_POS_OVER_10 * POS_OVER_10[i] +
            B_POS_OVER_5 * POS_OVER_5[i] +
            B_NEG_0_2 * NEG_0_2[i] + 
            B_NEG_2_5 * NEG_2_5[i] + 
            #B_NEG_5_10 * NEG_5_10[i] +
            #B_NEG_OVER_10 * NEG_OVER_10[i]  + 
            B_NEG_OVER_5 * NEG_OVER_5[i] +
            
            #B_AVG_SPEED * AVG_SPEED[i] + 
                           
            #colinear
            #B_LEFT_TURNS * LEFT_TURNS[i] +
            #B_RIGHT_TURNS * RIGHT_TURNS[i] +
            B_TOTAL_TURNS * TOTAL_TURNS[i] + 
            #B_SIGNALED_LEFT_TURNS * SIGNALED_LEFT_TURNS[i] +
            #B_UNSIGNALED_LEFT_TURNS * UNSIGNALED_LEFT_TURNS[i] +
            B_HIGHSTRESS_STRAIGHT * HIGHSTRESS_STRAIGHT[i] +

            # total distance
            B_DISTANCE_PREF *  TOTAL_DISTANCE[i] +
    
            B_PATH_SIZE_LOGIT * PATH_SIZE_LOGIT[i] 
            #B_PATH_SIZE * PATH_SIZE[i]
        )
    

# # Define the availability conditions for each alternative
# availability is 1 for each alternative (each is available)
#av = {i: 1 for i in range(1, 1+num_alternatives)}
av = {}
for i in range(1, 1 + num_alternatives):
    av[i] = Variable('alt{}_availability'.format(i))

# # Define the log probability using the logit model
#logprob = models.loglogit(V, av, OBSERVED)
logprob = models.loglogit(V, av, OBSERVED)

# # Create the Biogeme object
biog = bio.BIOGEME(database, logprob)
biog.modelName = 'route_choice_model_{}_{}{}'.format(date, save_fn[26:-4], road_class_suffix)

biog.calculate_null_loglikelihood(avail=av)

# # Estimate the parameters
results = biog.estimate()

betas = results.get_beta_values()

# # Print the results
param_df = results.get_estimated_parameters()
print(param_df)
print(results.short_summary())

# save results to csv
param_df.to_csv("{}.csv".format(biog.modelName))


