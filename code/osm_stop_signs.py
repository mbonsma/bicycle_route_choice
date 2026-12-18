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

# # Get OSM stop sign data
#
# Based off work done for Tessa Williams' paper in 2023

# ### Steps:
#
# - [x] download network for Toronto, test on a small area
# - [x] find stop sign tags ('highway': 'stop') in node
# - [x] figure out how to identify which street a stop sign applies to
# - [x] figure out how to identify if it is all-way ('stop':'all')

# For sure there is missing data here, i.e. Suncrest Drive and Glenorchy has no stop sign in the node info but there is one.
#
# Spot tested in an area in the east end. Notes:
# - use the unsimplified graph, since this retains more node information.
# - two-way and all-way stop signs can be distinguished with 'stop':'all' key pair for all-way stops
# - basically we will ignore two-way stop signs in assigning intersection stress and routing, since they will not lower the intersection stress and aren't helpful in crossing higher-stress segments. They mostly happen either at main roads or at T-intersections where we could detect the turn independently perhaps. Lots of missing data, but this is probably the best we can do.

import osmnx as ox
import pandas as pd
import numpy as np
import geopandas as gpd
from matplotlib import pyplot as plt
import contextily as cx
import shapely
from pyogrio import read_dataframe # faster than geopandas

# file dated Nov 2023 provided by City of Toronto
centreline = read_dataframe("../Cycling_data/route_choice/centreline/Centreline_2023-11-29/CENTRELINE_WGS84.shp")
utm_crs = centreline.estimate_utm_crs()
centreline = centreline.to_crs(utm_crs)

# get boundary of network
# osmnx needs lat long coordinate system
toronto_boundary = centreline.buffer(200).to_crs('EPSG:4326').union_all().exterior

toronto_boundary = shapely.geometry.Polygon(toronto_boundary)

# set download date to June 2023
# can't tell yet how I can confirm that this date thing worked
# https://github.com/gboeing/osmnx/blob/24d4843d3b2d4ed351a24c86e1e9e2593daa86ec/osmnx/settings.py#L96
ox.settings.overpass_settings = '[out:json][timeout:600][date:"2023-06-20T00:00:00Z"]'

# now we can get the "stop":"all" tag if it exists, to help separate all-way stops from the others
ox.settings.useful_tags_node.append('stop')

osmfilter = ox._overpass._get_network_filter("bike")

try:
    gdf_nodes = read_dataframe("data/osm_nodes_toronto.geojson")
    print("successfully reloaded")
except:
    G_toronto = ox.graph_from_polygon(toronto_boundary, 
                                 retain_all=True,
                                truncate_by_edge=True,
                                simplify=False,
                                custom_filter=osmfilter)

    gdf_nodes, gdf_edges = ox.graph_to_gdfs(G_toronto)
    gdf_nodes.to_file("data/osm_nodes_toronto.geojson")

# +
fig, ax = plt.subplots(figsize = (10,8))

gdf_nodes[(gdf_nodes['highway'] == 'stop')
        & (gdf_nodes['stop'] != 'all')].plot(ax = ax, label = 'osm stop signs', markersize = 5, alpha = 0.8, edgecolor = None)

gdf_nodes[(gdf_nodes['highway'] == 'stop')
        & (gdf_nodes['stop'] == 'all')].plot(ax = ax, label = 'osm all-way stop signs', markersize = 10, alpha = 0.8,
                                             edgecolor = None)


gdf_nodes[gdf_nodes['highway'] == 'traffic_signals'].plot(ax = ax, label = 'osm traffic signals', markersize = 5, alpha = 0.8)

cx.add_basemap(ax = ax, crs = gdf_nodes.crs, source = cx.providers.CartoDB.Positron)

ax.legend()

ax.set_yticks([])
ax.set_xticks([])

plt.tight_layout()

plt.savefig("osm_nodes_all.png", dpi = 200)

# +
fig, ax = plt.subplots(figsize = (10,8))

xmin=-79.43
xmax=-79.385
ymin=43.66
ymax=43.68

gdf_nodes[(gdf_nodes['highway'] == 'stop')
        & (gdf_nodes['stop'] != 'all')].cx[xmin:xmax, ymin:ymax].plot(ax = ax, label = 'osm stop signs', 
                                                                     markersize = 15)

gdf_nodes[(gdf_nodes['highway'] == 'stop')
        & (gdf_nodes['stop'] == 'all')].cx[xmin:xmax, ymin:ymax].plot(ax = ax, label = 'osm all-way stop signs',
                                                                     markersize = 15)



gdf_nodes[gdf_nodes['highway'] == 'traffic_signals'].cx[xmin:xmax, ymin:ymax].plot(ax = ax, label = 'osm traffic signals',
                                                                                  markersize = 10)


cx.add_basemap(ax = ax, crs = gdf_nodes.crs, source = cx.providers.CartoDB.Positron, zoom = 15)

ax.legend()

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)

ax.set_yticks([])
ax.set_xticks([])

plt.tight_layout()

plt.savefig("osm_nodes_sample.png", dpi = 200)
# -

stop_signs_and_signals = gdf_nodes[gdf_nodes['highway'].isin(['stop', 'traffic_signals'])]

stop_signs_and_signals.drop(columns = ['railway', 'ref']).to_file("data/osm_stop_signs_and_signals.geojson")
