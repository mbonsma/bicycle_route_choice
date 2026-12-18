# Bicycle route choice modelling in Toronto

This repo contains code for modelling bicycle route choice in Toronto ([preprint paper here](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7483424)) using GPS data collected as part of the [Toronto Household Activity-Travel Survey (THATS)](https://tmg.utoronto.ca/thats/). 

The [Index](https://github.com/mbonsma/bicycle_route_choice#index) describes all the included files and data, the [Model pipeline](https://github.com/mbonsma/bicycle_route_choice#model-pipeline) section describes the steps of processing data and running the model, and the [Results](https://github.com/mbonsma/bicycle_route_choice#results) section describes the model results.

## Index

### Figure generation scripts

* Table 5: attribute statistics [tables.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/tables.py)
* Figures 1-2: model estimates vs. choice set size and detour ratio [plot_changing_choice_set.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/plot_changing_choice_set.py)
* Figure 3, Tables 6-7: model parameter estimates [plot_model_results.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/plot_model_results.py)
* Figures 4-6: probability-weighted route overlap and attribute error [prediction.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/prediction.py)

#### Supplementary figure scripts

- [trip_stats.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/trip_stats.py): generate trip and demographic attribute statistics (time of day, date, trips by the same person, etc.)
- [choice_set_stats.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/choice_set_stats.py): calculate overlap stats and compare methods
- [tables.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/tables.py): trip statistics, detour ratio thresholds
- [plot_distance_threshold_model_results.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/plot_distance_threshold_model_results.py): sensitivity testing for distance threshold for removing short trips
- [plot_choice_sets.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/plot_choice_sets.py): map images and stats for choice sets
- [plot_psl.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/plot_psl.py): plot choice set correlations and path size logit statistics

### Data processing scripts

* [functions.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/functions.py): helper functions for data processing and analysis
* [THATS_expanded_data.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/THATS_expanded_data.py): filter full THATS dataset
* [filter_trips_1.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/filter_trips_1.py): filter bike trips for GPS errors - part 1
* [track_gps_errors.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/track_gps_errors.py): GPS error stats
* [filter_trips_2.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/filter_trips_2.py): filter bike trips for GPS errors - part 2
* [osm_stop_signs.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/osm_stop_signs.py): parse OSM stop sign locations
* [network_data.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/network_data.py): combine all road and land use data in single network file
* [map_matching.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/map_matching.py): prepare trip data for map matching
* [run_pgmapmatch.ipynb](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/run_pgmapmatch.ipynb): wrapper script for running pgMapMatch
* [map_match_stats.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/map_match_stats.py): summary statistics for matched trips
* [matched_trip_metrics.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/matched_trip_metrics.py): trip attributes for observed trips

### Model 

* [choice_set_generation.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/choice_set_generation.py): generate path-labeling choice set
* [doubly_stochastic_choice_set.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/doubly_stochastic_choice_set.py): generate doubly-stochastic choice set
* [calculate_trip_metrics.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/calculate_trip_metrics.py): trip attributes for choice set
* [create_params_grid.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/create_params_grid.py): create parameter grid to sweep detour ratio and choice set size
* [pivot_metrics_script.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/pivot_metrics_script.py): pivot trip metrics into the format required by biogeme
* [pivot_metrics_loop.sh](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/pivot_metrics_loop.sh): wrapper bash script for pivot_metrics_script.py
* [biogeme_script.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/biogeme_script.py): run biogeme
* [biogeme_loop.sh](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/biogeme_loop.sh): wrapper bash script for biogeme_script.py 

### Data

The following table lists data sources for the road and path network model.

| Dataset | Description | Link |
|---|---|---|
| Toronto centreline network | City of Toronto street network geometry, road classifications, and intersection IDs. A 2025-09 version is used to fix some segments; main analysis uses a 2023-11 version. | [Toronto Open Data](https://open.toronto.ca/dataset/toronto-centreline-tcl/) |
| Cycling network | City of Toronto cycling infrastructure, including facility types, installation dates, and upgrade dates. Uses 2025 files filtered to represent 2023 conditions. | [Toronto Open Data](https://open.toronto.ca/dataset/cycling-network/) and City of Toronto |
| Level of Traffic Stress (LTS) Network | Cycling network stress classifications and associated attributes, including traffic speeds and on-street parking. Uses November 2023 and July 2021 files provided by Bo Lin. | Not publicly available |
| Traffic signals | Locations, activation dates, and control types of traffic signals across Toronto. | [Toronto Open Data](https://open.toronto.ca/dataset/traffic-signals-tabular/) |
| OpenStreetMap (OSM) | Historical cycling network geometry, intersection connectivity, traffic signals, and stop signs. Used to identify all-way stops and correct false network intersections at bridges. | [OpenStreetMap](https://www.openstreetmap.org/) |
| Greater Toronto Area Digital Elevation Model (2002) | Digital elevation model used to calculate node elevations and road segment grades. Uses the GTA2002_DEM-SW files. | [Ontario GeoHub](https://geohub.lio.gov.on.ca/maps/mnrf::greater-toronto-area-gta-digital-elevation-model-2002/about) |
| Bridge locations | City of Toronto bridge locations and structural classifications. Used to identify potential false intersections in the street network. | [Toronto Open Data](https://open.toronto.ca/dataset/bridge-structure/) |
| Road lanes and width | City-provided road network data containing road widths and numbers of traffic lanes. | Not publicly available |
| Ontario Road Network (ORN) | Provincial road network containing speed limits, numbers of lanes, and road classifications. | [Ontario GeoHub](https://geohub.lio.gov.on.ca/datasets/mnrf::ontario-road-network-orn-road-net-element/about) |
| Toronto Land Use | University of Toronto land-use classifications digitized from official plan maps, including residential, mixed-use, employment, and natural areas. | [Borealis Data Repository](https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP3/1VMJAG) |
| Green Spaces | City of Toronto green-space polygons, including parks, cemeteries, golf courses, and hydro corridors. | [Toronto Open Data](https://open.toronto.ca/dataset/green-spaces/) |
| Tree Canopy / Land Cover (2018) | Toronto land-cover data used to estimate the fraction of each road segment covered by tree canopy (shade). | [Toronto Open Data](https://open.toronto.ca/dataset/topographic-mapping-treed-area/) |
| Poles | Locations and classifications of streetlight poles, pedestrian light poles, and combined traffic signal/light poles. Used to estimate street lighting coverage. | [Toronto Open Data](https://open.toronto.ca/dataset/topographic-mapping-poles/) |

## Model pipeline

1. Trip data filtering and cleaning
   - Filter full THATS dataset to just bike trips using [THATS_expanded_data.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/THATS_expanded_data.py).
   - Filter bike trips for GPS errors and other quality features using [filter_trips_1.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/filter_trips_1.py), [track_gps_errors.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/track_gps_errors.py), and [filter_trips_2.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/filter_trips_2.py). These produce "traces_bike_filtered_no_errors.csv" and "traces_bike_filtered_trimmed.csv". These two files are combined to produce a dataset of trips for map matching.
      - "traces_bike_filtered_no_errors.csv" - trips that did not need to be GPS error filtered
      - "traces_bike_filtered_trimmed.csv" - trips that were split and/or trimmed due to GPS errors
2. Build network
  - Parse OSM stop sign locations with [osm_stop_signs.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/osm_stop_signs.py).
  - Combine road and land use attributes with [network_data.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/network_data.py), starting from the fall 2023 centreline network as the base file. The output is "lts_cycling_2023_centreline_landuse_light.geojson", the network used in all further code.
3. Map matching (requires additional python packages)
  - A. [map_matching.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/map_matching.py)
    - Create postgres database for network file
    - Save trip data to GPX format
  - B. Run pgMapMatch
    - Clone the [pgMapMatch repo](https://github.com/amillb/pgMapMatch)
    - In the cloned pgMapMatch folder: edit config file, confirm column names are matching and database name is correct
    - In terminal: `conda activate pgmapmatch2` 
    - from pgMapMatch folder: run ipynb notebook [run_pgmapmatch.ipynb](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/run_pgmapmatch.ipynb) Takes about 3-4 hours for ~3300 traces, depends how long the traces are.
    - Produces "matched_routes_centreline_all_data_GPS_errors_filtered.csv"
4. Summarize matched trip statistics with [map_match_stats.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/map_match_stats.py) - produces "map_match_stats_2023_centreline.csv".
5. Generate choice sets
  - Generate path-labeling choice set with [choice_set_generation.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/choice_set_generation.py) 
  - Generate doubly-stochastic choice set with [doubly_stochastic_choice_set.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/doubly_stochastic_choice_set.py)
6. Process data into discrete choice model format
  - Calculate path attributes for observed trips with [matched_trip_metrics.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/matched_trip_metrics.py)
  - Calculate path attributes and path size overlap factors for full choice set with [calculate_trip_metrics.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/calculate_trip_metrics.py). Run twice, once for doubly stochastic choice set and once for path-labeling choice set, changing the `overall_method` parameter.
  - Generate parameter grid of detour ratio and choice set size for running biogeme with [create_params_grid.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/create_params_grid.py).
  - Pivot metrics into the right format for biogeme with [pivot_metrics_script.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/pivot_metrics_script.py) - this script can be run as a loop to sweep the detour ration and choice set size with [pivot_metrics_loop.sh](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/pivot_metrics_loop.sh) with the output of `create_params_grid.py`.
7. Run discrete choice model
  - Run biogeme for combinations of detour ratio and choice set size with [biogeme_loop.sh](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/biogeme_loop.sh) which runs [biogeme_script.py](https://github.com/mbonsma/bicycle_route_choice/blob/main/code/biogeme_script.py). This produces a results file for each parameter combination in html and csv format.
  - For the path labeling choice set, change to `overall_method = 'deterministic'` in biogeme_script.py. Two models were run: `python biogeme_script.py --n 27 --k 26 --detour 1.35 --roadclass False` and `python biogeme_script.py --n 27 --k 26 --detour 1.35 --roadclass True`.
8. Process results and create figures using the [figure generation scripts](https://github.com/mbonsma/bicycle_route_choice#figure-generation-scripts).
  - Move biogeme output files ('route_choice_model...') to a dated folder, e.g. 'results/2026-07-07' before running results scripts

