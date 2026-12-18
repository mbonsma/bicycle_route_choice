import pandas as pd
from tqdm import tqdm
import numpy as np
from matplotlib import pyplot as plt
import geopandas as gpd
import contextily as cx
from matplotlib_scalebar.scalebar import ScaleBar
import networkx as nx
from shapely.geometry import LineString, Point
import ast, math
from itertools import groupby

def lts_colour(df):
    """
    Creates a column called 'colour' which maps lts values to a colour.
    It also makes all columns lowercase, maybe undesirable, will see
    """
    
    # lowercase all columns
    df.columns = df.columns.str.lower()
    
    # define lts colours for plotting
    conditions = [
        (df['lts'] == 1),
        (df['lts'] == 2),
        (df['lts'] == 3),
        (df['lts'] == 4),
        ]

    # create a list of the values we want to assign for each condition
    values = ['g', 'b', 'y', 'r']

    # create a new column and use np.select to assign values to it using our lists as arguments
    df['colour'] = np.select(conditions, values, default = 'k')
    
    return df

def count_gps_errors(traces_bike_gdf,  atol=1e-4, rtol=1e-15):
    # use np.isclose for speeds and headings because of examples found with same speeds but slight numerical differences
    # consecutive flag code from: https://stackoverflow.com/a/45888072
    # rtol should be very low to use atol only

    gps_errors = []
    gps_error_sections = []
    all_sections = []
    
    # for tracking
    speed_error_count = 0
    heading_error_count = 0
    
    for section, group in tqdm(traces_bike_gdf.groupby('section_id')):
        group = group.sort_values(by = 'fmt_time')
        speed = pd.Series(~np.isclose(group.shift(-1)['speed'], group['speed'], atol=atol, rtol=rtol)).cumsum() # consecutive identical speeds
        heading = pd.Series(~np.isclose(group.shift(-1)['heading'], group['heading'], atol=atol*10, rtol=rtol)).cumsum() # consecutive identical headings
    
        df = pd.DataFrame()
        
        df['speed_flag'] = list(speed.map(speed.value_counts())) # use list to reset index to align indices
        df['heading_flag'] = list(heading.map(heading.value_counts()))
        df['latitude'] =  list(group['latitude'])
        df['longitude'] = list(group['longitude'])
        df['ts'] = list(group['ts'])

        df['section_id'] = section
        all_sections.append(df)

    return all_sections

def plot_matches(section_id, best_route, score, data_gdf, lts, savefig=True, close=True, basemap = True, lts_colour = False, lts_alpha = 0.3, buffer = 250, ax = None):

    # cartodb now requires a (free) api key: https://carto.com/basemaps/apikey/
    with open("cartodb_api_key.txt","r") as carto_file:
        cartodb_key = carto_file.read()

    # view the URLS for a provider by calling e.g. cx.providers.CartoDB.Voyager
    url = 'https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=' + cartodb_key

    if ax == None:
        fig, ax = plt.subplots(figsize = (10,10)) 

    if len(data_gdf[data_gdf['section_id2'] == section_id]) == 0:
        print('Setion not found in data GDF')
        return
        
    minx = data_gdf[data_gdf['section_id2'] == section_id].bounds.minx.min()
    maxx = data_gdf[data_gdf['section_id2'] == section_id].bounds.maxx.max()
    miny = data_gdf[data_gdf['section_id2'] == section_id].bounds.miny.min()
    maxy = data_gdf[data_gdf['section_id2'] == section_id].bounds.maxy.max()

    if lts_colour == True:
        color = lts.cx[minx-buffer:maxx+buffer, miny-buffer:maxy+buffer]['colour']
    else:
        color = 'b'
    
    lts.cx[minx-buffer:maxx+buffer, miny-buffer:maxy+buffer].plot(ax = ax, alpha = lts_alpha, linewidth = 1, 
                                                                  label = 'Road and path network', color = color)
    lts[lts['centreline_id'].isin(best_route)].plot(ax =ax, color = 'g', linewidth = 2.5, alpha = 0.7, label = 'Observed route', zorder = 40)
    data_gdf[data_gdf['section_id2'] == section_id].iloc[[0]].plot(ax = ax, marker = '*', markersize = 100, color = 'r', label = 'Route start')
    # yellow is later time, blue is earlier time
    data_gdf[data_gdf['section_id2'] == section_id].plot(ax = ax, column = 'ts', label = 'GPS points')
    # mark the start node

    max_extent = np.max([maxx-minx, maxy-miny])

    # I find the automatic zoom doesn't work great
    if max_extent < 1000:
        zoom = 16
    else: 
        zoom = 15

    if basemap == True:
        cx.add_basemap(ax = ax, zoom = zoom, crs = lts.crs, source=url)
    ax.set_xlim(minx-buffer, maxx+buffer)
    ax.set_ylim(miny-buffer, maxy+buffer)
    # north arrow and scalebar
    ax.add_artist(ScaleBar(1, location = 'lower right')) 
    ax.annotate("N", xy=(0.95,0.88), xytext=(0.95, 0.8), xycoords = 'axes fraction', horizontalalignment='center',
                arrowprops={"arrowstyle":"wedge",  "facecolor":"k"})

    ax.legend()
    ax.set_xticks([])
    ax.set_yticks([])
    if score < 0.01:
        ax.set_title("Section = {}, Score = {}".format(section_id, round(score,4)))
    else:
        ax.set_title("Section = {}, Score = {}".format(section_id, round(score,2)))
    plt.tight_layout()

    if savefig==True:
        plt.savefig("map_match_{}.png".format(section_id), dpi = 200)
    if close==True:
        plt.close()

    return ax

def create_simplified_graph_from_network(network, weights):
    """modified from Daniel's code
    This creates a graph with only the shortest edge between nodes if parallel edges exist

    Parameters:
    network (gdf): GeoDataFrame to turn into a graph
    weights (list[str]): list of columns in `network` to supply as edge weights for the graph

    Returns:
    graph (nx.Graph()): networkx undirected graph corresponding to network
    """
    graph = nx.Graph() #undirected graph, needs to be multigraph if we want to keep parallel edges
    for _, row in network.iterrows():
        geometry = row.geometry

        # EDGE ATTRIBUTES #
        lts = row['lts']
        distance = geometry.length
        distance_lts_weighted = distance*lts

        if isinstance(geometry, LineString):
            #start_node = tuple(geometry.coords[0])
            #end_node = tuple(geometry.coords[-1])
            start_node = row['from_intersection_id']
            end_node = row['to_intersection_id']
            
            edge = graph.get_edge_data(start_node, end_node)
            if edge != None: # another parallel edge exists, keep the shortest one
                length_prev = edge['length']
                
                if length_prev < distance:
                    continue
                else: # update edge
                    graph[start_node][end_node]['name'] = row['centreline_id']
                    graph[start_node][end_node]['lts'] = lts
                    graph[start_node][end_node]['dist_lts_weighted'] = distance_lts_weighted
                    graph[start_node][end_node]['length'] = distance
                    # add additional weights
                    for weight in weights:
                        graph[start_node][end_node][weight] = row[weight]

            else:       
                graph.add_edge(start_node, end_node,
                           name=row['centreline_id'],
                           LTS = int(lts), # this will throw an error if there are any NAN lts values
                           dist_lts_weighted = distance_lts_weighted,
                           length = distance)
                # add additional weights
                for weight in weights:
                    graph[start_node][end_node][weight] = row[weight]
            
    return graph

def get_start_and_end_nodes(section_id, matched_routes_df, lts):
    """
    Get start and end nodes for a trip based on map-matched route. 
    The map match returns a series of edges, but we don't know the direction of digitization, 
    so from the first and last edges of the matched route, extract the possible start and end nodes,
    then compare with the second and second-last edges. Overlapping nodes are not the start or end.

    Inputs:
    section_id : trip section id for GPS traces
    matched_routes_df : dataframe created after running pgMapMatch with route info and scores
    lts : base network file

    Returns:
    start_node, end_node : matched start and end nodes. If no node is identified, the node value is 0. 
    """
    
    matched_route = ast.literal_eval(matched_routes_df[matched_routes_df['section_id'] == section_id]['route'].values[0])

    if len(matched_route) > 1:
        if matched_route[-2] == matched_route[-1]: # last segment is traversed twice in the match, usually spurious
            matched_route = matched_route[:-1] # remove last segment from the match
    
    # match returns a sequence of edges
    # can use this to get the from and to nodes
    f_edge = matched_route[0]
    t_edge = matched_route[-1]

    # get nodes from network file
    start_nodes = lts[lts['centreline_id'] == f_edge][['from_intersection_id', 'to_intersection_id']].values
    end_nodes = lts[lts['centreline_id'] == t_edge][['from_intersection_id', 'to_intersection_id']].values

    snodes, scounts = np.unique(lts[lts['centreline_id'].isin(matched_route[:2])][['from_intersection_id', 'to_intersection_id']].values, return_counts = True)
    enodes, ecounts = np.unique(lts[lts['centreline_id'].isin(matched_route[-2:])][['from_intersection_id', 'to_intersection_id']].values, return_counts = True)

    # dummy values
    start_node = 0
    end_node = 0

    # if there is a loop at the start
    if np.all(scounts == 2): # cycle - then remove the first segment from the match
        start_nodes = lts[lts['centreline_id'] == matched_route[1]][['from_intersection_id', 'to_intersection_id']].values
        snodes, scounts = np.unique(lts[lts['centreline_id'].isin(matched_route[1:3])][['from_intersection_id', 'to_intersection_id']].values, return_counts = True)
        matched_length = lts[lts['centreline_id'].isin(matched_route[1:])].length.sum() # count the matched length minus the first segment

        lts_length_matched = np.zeros(4)
        for j, row in lts[lts['centreline_id'].isin(matched_route[1:])].iterrows():
            lts_length_matched[int(row['lts'] -1)] += row['geometry'].length
    
    # if there is a loop at the end
    if np.all(ecounts == 2): # cycle - then remove the last segment from the match
        end_nodes = lts[lts['centreline_id'] == matched_route[-2]][['from_intersection_id', 'to_intersection_id']].values
        enodes, ecounts = np.unique(lts[lts['centreline_id'].isin(matched_route[-3:-1])][['from_intersection_id', 'to_intersection_id']].values, return_counts = True)
        matched_length = lts[lts['centreline_id'].isin(matched_route[:-1])].length.sum() # count the matched length minus the last segment

        lts_length_matched = np.zeros(4)
        for j, row in lts[lts['centreline_id'].isin(matched_route[:-1])].iterrows():
            lts_length_matched[int(row['lts'] -1)] += row['geometry'].length
        
    for i, node in enumerate(snodes):
        if scounts[i] == 1 and node in start_nodes:
            start_node = node
    
    for i, node in enumerate(enodes):
        if ecounts[i] == 1 and node in end_nodes:
            end_node = node

    # if none of the above are true, node isn't assigned and 0 is returned
    return start_node, end_node

def nodes_to_edges(nodelist):
    """
    Returns edges as tuples of nodes, not as centreline IDs.
    """
    edges = []
    for n in range(len(nodelist)-1):
        edge = (nodelist[n], nodelist[n+1])
        edges.append(edge)
    return edges

def edges_to_nodes(matched_route, start_node, end_node, lts_df):
    """
    Return an ordered list of nodes for an ordered set of route edges
    This is potentially tricky because the edge directions might be reversed
    Uses the "get_start_and_end_nodes" function and goes from there
    Inputs:
    matched_route : a list of ordered edges of a route
    lts_df : geodataframe with the nodes for each edge
    """

    if len(matched_route) > 1:
        if matched_route[-2] == matched_route[-1]: # last segment is traversed twice in the match, usually spurious
            matched_route = matched_route[:-1] # remove last segment from the match

    nodelist = []
    
    # first edge
    nodes1 = lts_df[lts_df['centreline_id'] == matched_route[0]][['from_intersection_id', 'to_intersection_id']].values[0]
    
    if nodes1[1] == start_node: # flip the first edge
        nodes1 = nodes1[::-1]
    nodelist.append(nodes1)

    # then iterate through sucessive edges and flip to align with the preceeding edge if needed
    
    for segment in matched_route[1:]:
        nodes2 = lts_df[lts_df['centreline_id'] == segment][['from_intersection_id', 'to_intersection_id']].values[0]
    
        if nodes2[1] == nodes1[-1]: # flip the edge to align with previous
            #print("flipping")
            nodes2 = nodes2[::-1]
        nodelist.append(nodes2)
            
        nodes1 = nodes2
    
    # remove duplicate nodes from join
    a = list(np.array(nodelist).flatten())
    # this will return consecutive unique elements
    nodelist = [key for key, _group in groupby(a)]

    # allow a single loop returning to the same node, otherwise there should be no duplicates
    assert (len(np.unique(np.array(nodelist))) - len(nodelist)) <= 1

    return nodelist

def calculate_bearing(G, u, v):
    """
    Calculate compass bearing between two nodes in a graph
    Nodes must have coordinates defined in a crs that can be used to measure distance (i.e. UTM)
    Modified from https://github.com/maxtmng/shortest_path_turn_penalty/blob/main/shortest_path_util.py
    """
    y1, x1 = G.nodes[u]['y'], G.nodes[u]['x']
    y2, x2 = G.nodes[v]['y'], G.nodes[v]['x']
    delta_x = x2 - x1
    delta_y = y2 - y1

    # atan2 is the angle from the positive x-axis to the vector in a counter-clockwise direction. 
    # so subtract pi/2 to get to the positive y-axis (north), then flip the sign to get compass bearing
    initial_bearing = -(math.atan2(delta_y, delta_x) - np.pi/2)
    compass_bearing = (math.degrees(initial_bearing) + 360) % 360
    return compass_bearing

def add_bearing(G_dir, nodes_df):
    for node in tqdm(G_dir.nodes):
        G_dir.nodes[node]['x'] = nodes_df[nodes_df['node_id'] == node]['geometry'].x.values[0]
        G_dir.nodes[node]['y'] = nodes_df[nodes_df['node_id'] == node]['geometry'].y.values[0]

    for edge in tqdm(G_dir.edges):
        G_dir[edge[0]][edge[1]]['bearing'] = calculate_bearing(G_dir, edge[0], edge[1])

    return G_dir

def is_left_turn(bearing1, bearing2):
    relative_bearing = (bearing2 - bearing1) % 360
    return 180 < relative_bearing < 300

def is_right_turn(bearing1, bearing2):
    relative_bearing = (bearing2 - bearing1) % 360
    return 60 < relative_bearing < 180

def is_backtrack(bearing1, bearing2):
    relative_bearing = (bearing2 - bearing1) % 360
    relative_bearing == 180

def calculate_turns(G):
    """
    Calculate turning movements for all pairs of edges in the graph
    Use directed graph
    Modified from https://github.com/maxtmng/shortest_path_turn_penalty/blob/main/shortest_path_util.py
    """
    turns = {}

    for node in G.nodes():
        in_edges = list(G.in_edges(node, data=True))
        out_edges = list(G.out_edges(node, data=True))
        
        for u, _, data_in in in_edges:
            for _, v, data_out in out_edges:
                if is_left_turn(data_in['bearing'], data_out['bearing']):
                    turns[int(u), int(node), int(v)] = 'left'
                elif is_right_turn(data_in['bearing'], data_out['bearing']):
                    turns[int(u), int(node), int(v)] = 'right'
                elif is_backtrack(data_in['bearing'], data_out['bearing']):
                    turns[int(u), int(node), int(v)] = 'backtrack'
                # anything else is no turn - assume straight

    return turns

def calculate_turns_from_nodes(path_nodes, nodes_df, lts_df, turns, G, 
                    node2lts, node2ltsmessage, node2sig, node2osm, edge2lts):
    """
    Use the calculated turns to gather turn statistics - replaces calculate_turns_from_nodes

    Inputs:
    path_nodes : list of nodes for a given path
    nodes_df : geodataframe for all network nodes
    lts_df : network dataframe
    turns : dictionary of turn definitions in the form {(node1, node2): turn movement}
    G : undirected network graph (created from lts_df), used to measure node degree
    node2lts : dictionary mapping node id to intersection lts
    node2ltsmessage :  dictionary mapping node id to intersection lts message
    node2sig : dictionary mapping node id to intersection signal
    node2osm : dictionary mapping node id to intersection stop sign
    edge2lts : dictionary mapping edge to lts in the form {(node1, node2): lts}
    """
    turn_dirs = []
    signal_type = []
    intersection_lts = []
    intersection_lts_message = []
    approach_lts = []
    node_ids = []
    cross_value = []
    num_departing_edges = []
    
    for i in range(1, len(path_nodes) - 1):
        node1 = path_nodes[i - 1]
        node2 = path_nodes[i]
        node3 = path_nodes[i + 1]
    
        node_ids.append(node2)
        intersection_lts.append(node2lts[node2])
        intersection_lts_message.append(node2ltsmessage[node2])

        # number of edges to or from node 2
        num_departing_edges.append(G.degree[node2])

        approach_lts.append(edge2lts[(node1, node2)])
        
        try:
            turn_dirs.append(turns[(int(node1), int(node2), int(node3))])
        except: # if it's not in the list, it's a straight movement
            turn_dirs.append('none')
    
        if node2sig[node2] != 0: # then has traffic signal
            signal_type.append("signal")
        elif node2osm[node2] == 'stopall': # use only all-way stops
            signal_type.append("stop")
        else:
            signal_type.append("none")

    assert len(turn_dirs) == len(signal_type)
    assert len(turn_dirs) == len(intersection_lts)

    turns_df = pd.DataFrame()
    turns_df['node_id'] = node_ids
    turns_df['turn_dir'] = turn_dirs
    turns_df['signal_type'] = signal_type
    turns_df['intersection_lts'] = intersection_lts
    turns_df['intersection_lts_message'] = intersection_lts_message
    turns_df['approach_lts'] = approach_lts
    turns_df['num_intersecting_edges'] = num_departing_edges

    return turns_df

def summarize_turns(turns_df):
    sections = []
    num_straight = []
    num_left = []
    num_right = []
    num_unsignaled_left = []
    num_controlled_left = []
    num_controlled_right = []
    num_signaled = []
    
    for section, turns_df_section in turns_df.groupby('section_id'):
        sections.append(section)
        # type 1a-ii: travelling straight, no control, and crossing a higher-stress street
        # filtered to LTS > 2 intersections
        # sometimes this happens when the LTS of the street you're on changes - do we want to account for that?
        straight = turns_df_section[(turns_df_section['turn_dir'] == 'none')
                    & (turns_df_section['signal_type'] == 'none')
                    & (turns_df_section['intersection_lts'] > turns_df_section['approach_lts'])
                    & (turns_df_section['intersection_lts'] > 2)]['node_id']
    
        # unsignalized left turn where intersection lts > 2
        stress_leftturn = turns_df_section[(turns_df_section['turn_dir'] == 'left')
                                & (turns_df_section['signal_type'] == 'none')
                                & (turns_df_section['intersection_lts'] > 2)]
    
        # stop light or all-way stop sign
        controlled_leftturn = turns_df_section[(turns_df_section['turn_dir'] == 'left')
                                & (turns_df_section['signal_type'] != 'none')]

        controlled_rightturn = turns_df_section[(turns_df_section['turn_dir'] == 'right')
                                                & (turns_df_section['signal_type'] != 'none')]

        # traffic signals
        traffic_signal = turns_df_section[(turns_df_section['signal_type'] == 'signal')]
        
        num_left.append(turns_df_section[(turns_df_section['turn_dir'] == 'left')].shape[0])
        num_right.append(turns_df_section[(turns_df_section['turn_dir'] == 'right')].shape[0])
        num_straight.append(straight.shape[0])
        num_unsignaled_left.append(stress_leftturn.shape[0])
        num_controlled_left.append(controlled_leftturn.shape[0])
        num_controlled_right.append(controlled_rightturn.shape[0])
        num_signaled.append(traffic_signal.shape[0])

    turns_summary = pd.DataFrame()
    turns_summary['section_id'] = sections
    turns_summary['left_turns'] = num_left # total left turns of any type
    turns_summary['right_turns'] = num_right # total right turns of any type
    turns_summary['stress_straight'] = num_straight # travelling straight, no intersection control, and crossing a higher-stress street or be coming a higher-stress street
    turns_summary['left_nosignal'] = num_unsignaled_left #unsignalized left turn where intersection lts > 2
    turns_summary['left_control'] = num_controlled_left # stop light or all-way stop
    turns_summary['right_control'] = num_controlled_right # stop light or all-way stop
    turns_summary['signal'] = num_signaled

    return turns_summary

def edges_to_centreline_fn(edges, edges_to_centreline_dict):
    centreline_ids = []
    for e in edges:
        centreline_ids.append(edges_to_centreline_dict[e])
    return centreline_ids

def calculate_path_membership(choice_set, num_alternatives, lts_simple):
    """
    Create a dataframe for all the segments in the choice set and count the membership of
    each choice set member.

    Inputs:
    choice_set : dataframe of choice set members with columns ['section_id', 'path_id', 'method', and 'path_nodes']
    num_alternatives : number of alternatives in the choice set - can be fixed to the largest possible number across the 
                        set of trips

    Returns:
    choice_set_gdf : geodataframe of the set of segments in the choice set with numbered columns indicating each segment's 
                    membership in the corresponding numbered route.
    """

    # create list of edges in entire choice set and group membership
    choice_set_gdf = lts_simple.iloc[[]] # empty dataframe
    # add path membership columns - one column for each alternative
    choice_set_gdf[list(range(num_alternatives))] = pd.DataFrame([[np.nan]*(num_alternatives)], 
                                                                     index=choice_set_gdf.index)
    
    for i, row in choice_set.iterrows():
        edges = []
        try:
            nodelist = ast.literal_eval(row['path_nodes'])
        except:
            nodelist = eval(row['path_nodes'])

        for j in range(len(nodelist)-1):
            edge = (nodelist[j], nodelist[j+1])
            edges.append(edge)
        path_gdf = lts_simple[(lts_simple['edge1'].isin(edges)) |
                        (lts_simple['edge2'].isin(edges))]
        choice_set_gdf = pd.concat([choice_set_gdf, path_gdf]).drop_duplicates(subset = 'centreline_id')  
    
        # assign path membership - put a 1 in the path column if that segment is in it
        choice_set_gdf.loc[choice_set_gdf['centreline_id'].isin(path_gdf['centreline_id']), row['path_id']] = 1
        #path_ids.append(row['path_id'])
        
    # choice set membership delta value = # of times that segment appears in the choice set
    # sometimes there are less than the max choice set alternatives
    choice_set_gdf['delta_al'] = choice_set_gdf[list(range(num_alternatives))].sum(axis = 1)

    # check delta_al constraints - could be path overlaps such that min delta_al is > 1, even if all paths are unique
    assert choice_set_gdf['delta_al'].min() >= 1 
    assert choice_set_gdf['delta_al'].max() <= choice_set.shape[0]

    return choice_set_gdf

def remove_overlapping_routes(choice_set_gdf, overlap_subdf, num_alternatives, similarity_threshold=0.8, keep_observed=True):
    """
    Iteratively remove routes from a choice set until the maximum similarity across all routes == similarity_threshold.
    Here we remove the longest overlapping route first, all else being equal.

    Inputs:
    choice_set_gdf : geodataframe of the set of segments in the choice set (for a single section id) with numbered columns 
                    indicating each segment's membership in the corresponding numbered route.
    overlap_df : summary of overlap fractions for the choice set (for a single section id)
    num_alternatives : number of alternatives in the choice set (upper bound), indexed from 1. Usually == choice_set['path_id'].max() + 1
    similarity_threshold : maximum similarity for routes in the choice set. If similarity_threshold == 1, then
                    only fully-overlapping routes are removed.
    keep_observed : if keep_observed == True, force the observed route to be retained in the choice set. 
                    Otherwise, it may get removed due to high overlap.
    """
    count = 0
    routes_removed = []
    while np.any(overlap_subdf['fraction_unique'] <= (1-similarity_threshold)): # while there are any overlapping routes over threshold:
        if keep_observed==True:
            overlap_df2 = overlap_subdf[overlap_subdf['method'] != 'observed']
        else:
            overlap_df2 = overlap_subdf
        
        remove = overlap_df2.sort_values(by = ['fraction_unique', 'route_length'], 
                                                                ascending = [True, False]).iloc[0]['path_id']
    
        # set that path to na
        choice_set_gdf[remove] = np.nan
    
        # recalculate delta
        choice_set_gdf['delta_al'] = choice_set_gdf[list(range(num_alternatives))].sum(axis = 1)
    
        # recalculate overlap
        num_unique_segments = []
        path_ids = []
        route_lens = []
        len_unique = []
        methods = []
        for i in range(num_alternatives):
            route = choice_set_gdf[['length', i, 'delta_al']].dropna()
        
            if route.shape[0] == 0:
                continue # route has been removed
                
            # length and number of unique route elements
            # if delta_al == 1, that segment is alone in the choice set
            num_unique_segments.append(route[route['delta_al'] == 1].shape[0])
            path_ids.append(i)
            route_lens.append(route['length'].sum())
            len_unique.append(route[route['delta_al'] == 1]['length'].sum())
            methods.append(overlap_subdf[overlap_subdf['path_id'] == i]['method'].values[0])
    
        overlap_subdf = pd.DataFrame()
        overlap_subdf['route_length'] = route_lens
        overlap_subdf['len_unique'] = len_unique
        overlap_subdf['path_id'] = path_ids
        overlap_subdf['method'] = methods
        overlap_subdf['fraction_unique'] = overlap_subdf['len_unique'] / overlap_subdf['route_length']
    
        routes_removed.append(remove)
        count += 1
    return choice_set_gdf, overlap_subdf, routes_removed

def simplify_network(lts):
    """
    Drop parallel edges in the road network, keeping the shortest one.
    For shortest-path routing, this will generally suffice over the full network
    and allows us to not worry about multigraphs.

    Inputs: 
    lts : road network geodataframe

    Returns:
    lts_simple : road network geodataframe with parallel edges removed
    """
    # create both directions of edge to go from graph to map
    lts['edge1'] = list(zip(lts['from_intersection_id'], lts['to_intersection_id']))
    lts['edge2'] = list(zip(lts['to_intersection_id'], lts['from_intersection_id']))

    # find shortest edge if parallel edges exist
    lts['combined_edge'] = (lts['edge1'] + lts['edge2']).apply(set) # combine both edge directions
    lts['length'] = lts.length
    # sort nodes to facilitate parallel edge comparison
    lts['combined_edge'] = lts['combined_edge'].apply(tuple).apply(np.sort).apply(tuple) 
    # sort edges by length, drop parallel edges that are longer
    lts_simple = lts.sort_values(by='length').drop_duplicates(subset = 'combined_edge', keep='first')

    return lts_simple

def edges_to_centreline_fn(edges, edges_to_centreline_dict):
    centreline_ids = []
    for e in edges:
        centreline_ids.append(edges_to_centreline_dict[e])
    return centreline_ids

def calculate_metrics(path_gdf):
    """
    Measure various attributes along a path
    """
    
    # define infrastructure categories
    trail = ['Multi-Use Trail', 'Multi-Use Trail - Entrance', 'Multi-Use Trail - Boulevard', 'Multi-Use Trail - Existing Connector',
              'Multi-Use Trail - Existing Connector']
    cycle_track = ['Cycle Track', 'Bi-Directional Cycle Track', 'Cycle Track - Contraflow']
    bike_lane = ['Bike Lane', 'Bike Lane - Contraflow', 'Bike Lane - Buffered']
    
    length = path_gdf['length'].sum() # route length in metres
    lts_length = path_gdf.groupby('lts')['length'].sum() # route length in each lts category

    # cycling infrastructure types
    # include city road class in trail type
    trail_length = path_gdf[(path_gdf['INFRA_HIGH'].isin(trail))
                            | (path_gdf['feature_code_desc'].isin(['Trail', 'Walkway']))]['length'].sum() 
    cycle_track_length = path_gdf[path_gdf['INFRA_HIGH'].isin(cycle_track)]['length'].sum()
    bike_lane_length = path_gdf[path_gdf['INFRA_HIGH'].isin(bike_lane)]['length'].sum()

    # longest connected component
    path_gdf['low_stress'] = (np.all(path_gdf[['intersection_lts_to', 
                                                    'intersection_lts_from']] <= 2, axis = 1) 
                                                & (path_gdf['lts'] <= 2))
    
    path_gdf['trail_or_cycle_track'] = (path_gdf['INFRA_HIGH'].isin(cycle_track + trail)
                                | (path_gdf['feature_code_desc'].isin(['Trail', 'Walkway'])))
    # cumsum for NOT the condition of interest, then find largest segment, then 
    # get segment value, then get those sections
    lts_int_cumsum = np.cumsum(path_gdf['low_stress'] != True)
    lts_cumsum = np.cumsum(path_gdf['lts'] > 2)
    # with intersections
    longest_lowstress_component_w_int = path_gdf[lts_int_cumsum 
                        == lts_int_cumsum.value_counts().argmax()]['length'].sum()
    longest_lowstress_component = path_gdf[lts_cumsum == lts_cumsum.value_counts().argmax()]['length'].sum()
    
    infra_cumsum = np.cumsum(path_gdf['trail_or_cycle_track'] != True)
    longest_infra_component = path_gdf[infra_cumsum 
                        == infra_cumsum.value_counts().argmax()]['length'].sum()
    

    avg_vehicle_speed = (path_gdf['Final_Spee']*path_gdf['length']).sum() / path_gdf['length'].sum()
    
    # elevation and grade
    abs_grade_sum = path_gdf['abs_grade'].sum()
    abs_elev_sum = np.abs(path_gdf['elevation_change']).sum()

    # greenspace and land use
    greenspace_len = path_gdf[path_gdf['any_greenspace'] == True]['length'].sum()

    neighbourhood_len = path_gdf[(path_gdf['Neighbourhoods'] == 1)
                                 | (path_gdf['ApartmentNeighbourhoods'] == 1)]['length'].sum()
    mixeduse_len = path_gdf[path_gdf['MixedUse'] == 1]['length'].sum()
    employment_len = path_gdf[(path_gdf['GeneralEmployment'] == 1)
                                 | (path_gdf['CoreEmploymentAreas'] == 1)]['length'].sum()

    # shade and lighting
    shaded_len = (path_gdf['shade'] * path_gdf['length']).sum()
    lighted_len = (path_gdf['light'] * path_gdf['length']).sum()

    local_road_len = path_gdf[path_gdf['feature_code_desc'].isin(['Local', 'Laneway',
                                                                'Pending', 'Other',
                                                                 'Access Road'])]['length'].sum()
    
    collector_len = path_gdf[path_gdf['feature_code_desc'] == 'Collector']['length'].sum()
    arterial_len = path_gdf[path_gdf['feature_code_desc'].isin(['Minor Arterial', 
                                                               'Major Arterial',
                                                               'Major Arterial Ramp',
                                                               'Minor Arterial Ramp'])]['length'].sum()

    arterial_lane_len = path_gdf[(path_gdf['feature_code_desc'].isin(['Minor Arterial', 
                                                               'Major Arterial',
                                                               'Major Arterial Ramp',
                                                               'Minor Arterial Ramp']))
                                & (path_gdf['INFRA_HIGH'].isin(bike_lane))]['length'].sum()

    arterial_track_len = path_gdf[(path_gdf['feature_code_desc'].isin(['Minor Arterial', 
                                                               'Major Arterial',
                                                               'Major Arterial Ramp',
                                                               'Minor Arterial Ramp']))
                                & (path_gdf['INFRA_HIGH'].isin(cycle_track))]['length'].sum()

    collector_lane_len = path_gdf[(path_gdf['feature_code_desc'] == 'Collector')
                            & (path_gdf['INFRA_HIGH'].isin(bike_lane))]['length'].sum()

    collector_track_len = path_gdf[(path_gdf['feature_code_desc'] == 'Collector')
                            & (path_gdf['INFRA_HIGH'].isin(cycle_track))]['length'].sum()


    local_infra_len = path_gdf[(path_gdf['feature_code_desc'].isin(['Local', 'Laneway',
                                                                'Pending', 'Other',
                                                                 'Access Road']))
                             & (path_gdf['INFRA_HIGH'].isin(bike_lane + cycle_track))]['length'].sum()

    return (length, lts_length, trail_length, cycle_track_length, bike_lane_length, 
            longest_lowstress_component, longest_lowstress_component_w_int, longest_infra_component,
            abs_grade_sum, abs_elev_sum,
            greenspace_len, neighbourhood_len, mixeduse_len, employment_len,
            shaded_len, lighted_len, local_road_len, collector_len, arterial_len, 
            arterial_lane_len, arterial_track_len, collector_lane_len, collector_track_len,
            local_infra_len,
           avg_vehicle_speed)

def add_grade_and_wrongway(G_dir, lts):
    """
    Add grade and wrongway travel to graph
    """
    
    count = 0
    for edge in tqdm(G_dir.edges(data=True)):
        #if count > 3000:
        #    break
        oneway = -1 # default
        fnode = edge[0]
        tnode = edge[1]
        row = lts[lts['centreline_id'] == edge[2]['name']]
    
        if np.any((row['oneway_dir_code'] == 0) | (row['INFRA_HIGH'].isin(['Bike Lane - Contraflow', 'Cycle Track - Contraflow', 'Bi-Directional Cycle Track']))):
            oneway = 0 # travel allowed in this direction
        
        elif np.all((row['to_intersection_id'] == tnode) & (row['from_intersection_id'] == fnode)):
            # follows direction of digitization
            if (row['oneway_dir_code'] == 1).values[0]:
                oneway = 0 # travel allowed in this direction
            elif (row['oneway_dir_code'] == -1).values[0]:
                oneway = 1 # travel NOT allowed in this direction
                
        elif np.all((row['to_intersection_id'] == fnode) & (row['from_intersection_id'] == tnode)):
            # against direction of digitization
            if (row['oneway_dir_code'] == -1).values[0]:
                oneway = 0 # travel allowed in this direction
            elif (row['oneway_dir_code'] == 1).values[0]:
                oneway = 1 # travel NOT allowed in this direction
    
        # make sure assignment happened
        assert oneway in [0,1] 
        
        G_dir[fnode][tnode]['oneway'] = oneway
        
        # grade
        if np.all((row['to_intersection_id'] == tnode) & (row['from_intersection_id'] == fnode)):
            # follows direction of digitization
            G_dir[fnode][tnode]['grade'] = row['grade'].values[0]
        elif np.all((row['to_intersection_id'] == fnode) & (row['from_intersection_id'] == tnode)):
            # against direction of digitization
            G_dir[fnode][tnode]['grade'] = -row['grade'].values[0] # flip the sign of grade
    
        # make sure assignment happened
        assert 'grade' in G_dir[fnode][tnode]
        
        count += 1    

    # check: for each directed edge, the edge in the opposite direction should have the opposite sign grade
    for i, edge in tqdm(enumerate(G_dir.edges)):
        if np.isnan(G_dir[edge[1]][edge[0]]['grade']):
            continue
        assert G_dir[edge[0]][edge[1]]['grade'] == -G_dir[edge[1]][edge[0]]['grade']

    return G_dir

def path_grade_and_wrongway(path_nodes, G_dir):
    """
    Calculate grade categories along path
    Use G_dir and node sequence to get correct direction of travel

    Inputs:
    path_nodes: list of nodes traversed in the path in order
    G_dir: directed graph of the road network

    Returns:
    grades: list of grade of each edge in the path
    lengths: list of lengths of each edge in the path
    """
    edges = nodes_to_edges(path_nodes)

    grades = []
    lengths = []
    wrongway_edges = []
    for e in edges:
        data = G_dir.edges[e]
        grades.append(data['grade'])
        lengths.append(data['length'])
        wrongway_edges.append(data['oneway'])

    return np.array(grades), np.array(lengths), np.array(wrongway_edges)
    

def process_trip_metrics(df):
    # fill missing lts values with 0
    trip_metrics = pd.DataFrame(df).fillna(0)
    # group by section and order by path ID
    trip_metrics = trip_metrics.sort_values(by = ['section_id', 'path_id'])
    trip_metrics = trip_metrics.rename(columns = {1.0:'lts1',  2.0:'lts2', 3.0:'lts3', 4.0:'lts4'})
    trip_metrics['lts_weighted_length'] = (trip_metrics['lts1']*1 
                                           + trip_metrics['lts2']*2
                                           + trip_metrics['lts3']*3
                                           + trip_metrics['lts4']*4)

    return trip_metrics

def deduplicate(seq):
    # from https://stackoverflow.com/questions/480214/how-do-i-remove-duplicates-from-a-list-while-preserving-order
    seen = set()
    seen_add = seen.add
    return [x for x in seq if not (x in seen or seen_add(x))]

def calculate_choice_set_overlap(choice_sets, overall_method, k):
    """
    Calculate overlap between all members of the choice set. 
    Can include the observed route if it is supplied as part of the choice set.

    Inputs:
    choice_sets : dataframe of choice sets for each trip. 
    overall_method : label for saving the dataframe of overlaps

    Returns:
    """
    num_alternatives = choice_sets['path_id'].max() + 1 # add 1 for python indexing

    num_unique_segments = []
    route_lens = []
    len_unique = []
    path_ids = []
    section_ids = []
    methods = []
    
    for section_id, group in tqdm(choice_sets.groupby('section_id')):
    
        # drop identical members of choice set
        choice_set = group.drop_duplicates(subset = ['section_id','path_nodes'], keep = 'first')
    
        if len(choice_set) < 2: # if only 1 alternative, skip
            continue
    
        choice_set_gdf = calculate_path_membership(choice_set, num_alternatives, lts_simple)
    
        # calculate route overlap within choice set
        for i in range(num_alternatives):
            route = choice_set_gdf[['length', i, 'delta_al']].dropna()
        
            if route.shape[0] == 0:
                continue # route has been removed
                
            # length and number of unique route elements
            # if delta_al == 1, that segment is alone in the choice set
            num_unique_segments.append(route[route['delta_al'] == 1].shape[0])
            route_lens.append(route['length'].sum())
            len_unique.append(route[route['delta_al'] == 1]['length'].sum())
            path_ids.append(i)
            section_ids.append(section_id)
            methods.append(choice_set[choice_set['path_id'] == i]['method'].values[0])

    overlap_df = pd.DataFrame()
    overlap_df['section_id'] = section_ids
    overlap_df['path_id'] = path_ids
    overlap_df['method'] = methods
    overlap_df['num_unique_segments'] = num_unique_segments
    overlap_df['route_length'] = route_lens
    overlap_df['len_unique'] = len_unique
    
    overlap_df['fraction_unique'] = overlap_df['len_unique'] / overlap_df['route_length']

    overlap_df.to_csv("data/choice_set_internal_overlap_{}_k_{}.csv".format(overall_method, k), index = None)