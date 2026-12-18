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

# # Filter THATS trips to Toronto, Hamilton, and Mississauga

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon
import numpy as np

# census subdivision file: upper level site: https://www12.statcan.gc.ca/census-recensement/2021/geo/sip-pis/boundary-limites/index2021-eng.cfm?year=21
csd_boundaries = gpd.read_file("../Cycling_data/route_choice/lcsd000a21a_e/lcsd000a21a_e.shp")

# there is another "Hamilton" CSD around Coburg - this is Hamilton Township, not Hamilton the city
tor_miss_ham = csd_boundaries[(csd_boundaries['CSDNAME'].isin(["Hamilton", "Toronto", "Mississauga", "Brampton"]))
              & (csd_boundaries['CSDTYPE'].isin(['C', 'CY']))]

# Trips are split into sections if the mode changes.

# THATS data is private
trips_all = pd.read_csv("../Cycling_data/THATS/original_data/Trips.csv")

print(trips_all.shape)

# From [this paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7435420), 
# we have better imputed labels we can try to use. 

fn = "../Cycling_data/THATS/Clean_Tour_Imputed_modes_Labelled_Purposes_EMME_info_AveParking_March6.csv"
trips_new_labels = pd.read_csv(fn)

bike_trips_new_labels = trips_new_labels[np.any(trips_new_labels[['predicted_modes_newer_code', 'predicted_modes_new_code', 
                                          'manual_modes_new_code', 'manual_modes_newer_code', 'Imputed_Modes', 'Final_Mode']] == 'bike', axis = 1)]

bike_trips_new_labels = bike_trips_new_labels[np.all(bike_trips_new_labels[['Imputed_Modes']] == 'bike', axis = 1)]

# We take the manual mode as the ground truth and add trips with no manual label and a predicted bicycling label.

print(trips_all[(trips_all['manual_mode'] == 'bike')].shape)
print(trips_all[((trips_all['predicted_modes'] == 'BICYCLING') & (trips_all['manual_mode'].isna()))].shape)

print(trips_all[(trips_all['manual_mode'] == 'bike') 
        | ((trips_all['predicted_modes'] == 'BICYCLING') & (trips_all['manual_mode'].isna()))].shape) # without Ladan's data

trips_bike = trips_all[(trips_all['manual_mode'] == 'bike') 
        | ((trips_all['predicted_modes'] == 'BICYCLING') & (trips_all['manual_mode'].isna()))
       | ((trips_all['section_id'].isin(bike_trips_new_labels['section_id'])) & (trips_all['manual_mode'].isna()))] 

# Ladan's data adds 7 trips, two that were predicted to be bus and two that were predicted to be car. 
print(trips_all[((trips_all['section_id'].isin(bike_trips_new_labels['section_id'])) & (trips_all['manual_mode'].isna()))]['predicted_modes'].value_counts())

# +
# get trip start and end points
start_points = gpd.GeoDataFrame(trips_bike, geometry=gpd.points_from_xy(trips_bike['start_loc_lon_section'], 
                                                                        trips_bike['start_loc_lat_section']),
                               crs="EPSG:4326")

end_points = gpd.GeoDataFrame(trips_bike, geometry=gpd.points_from_xy(trips_bike['end_loc_lon_section'], 
                                                                        trips_bike['end_loc_lat_section']),
                             crs="EPSG:4326")
# -

utm_crs = tor_miss_ham.estimate_utm_crs()

tor_miss_ham = tor_miss_ham.to_crs(utm_crs)
start_points = start_points.to_crs(utm_crs)
end_points = end_points.to_crs(utm_crs)

# +
end_sections = []
start_sections = []

for i, row in tor_miss_ham.iterrows():

    end_df = end_points[end_points.within(tor_miss_ham.loc[i].geometry.buffer(10))]
    end_df['end_city'] = row['CSDNAME']
    start_df = start_points[start_points.within(tor_miss_ham.loc[i].geometry.buffer(10))]
    start_df['start_city'] = row['CSDNAME']

    end_sections.append(end_df)
    start_sections.append(start_df)
# -

bike_trips_filtered = pd.concat(end_sections).merge(pd.concat(start_sections)[['section_id', 'start_city']], 
                                                    on = 'section_id', how = 'outer')

bike_trips_filtered = bike_trips_filtered[~(bike_trips_filtered['end_city'].isna()) &~(bike_trips_filtered['start_city'].isna())]

# these are the distribution of start and end cities
# we only add a few hundred by going outside Toronto. 
print(bike_trips_filtered[['start_city', 'end_city']].value_counts())

# ## Subset traces to bike trips only
#

# very big file
traces = pd.read_csv("../Cycling_data/THATS/original_data/Traces.csv")

traces_bike = traces[traces['section_id'].isin(bike_trips_filtered['section_id'])]

# there are a handful of trips that don't have a matching section ID in the traces file - discard these?
print(bike_trips_filtered[~bike_trips_filtered['section_id'].isin(traces_bike['section_id'])].shape)

bike_trips_filtered = bike_trips_filtered[bike_trips_filtered['section_id'].isin(traces_bike['section_id'])]

# assert that they match
assert np.all(np.sort(traces_bike['section_id'].unique()) == np.sort(bike_trips_filtered['section_id'].unique()))

traces_bike.to_csv("data/traces_bike_unfiltered.csv", index = None)

bike_trips_filtered.to_csv("data/bike_trips_unfiltered.csv", index = None)
