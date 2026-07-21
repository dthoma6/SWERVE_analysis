#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 25 10:21:35 2026

@author: Dean Thomas
"""

import pandas as pd
import numpy as np
from os.path import join, basename, dirname

# Read Lucy's SWERVE data
datadict = pd.read_pickle('./data/regression_results_gic_max.pkl')

# We will combine the events in Lucy's data into one dataframe.

# Initialize list of dataframes where we will store a dataframe for each event
df_list = []

# Loop through Lucy's data dictionary
for i, key in enumerate(datadict):
    # Read each entry in the dictionary. Each entry is a storm.
    data = datadict[key]
    
    # We keep only some of Lucy's data.  Based on Lucy's paper, alpha_beta will be important.  Based on other analyses, 
    # I'm guessing that Kp, Bz, and Vx will be important.  Dst and SYM-H are similar to Kp, so we don't use them.
    tmp = pd.DataFrame()
    tmp['gic_max'] = data['automated_error']['gic_max']
    # tmp['alpha_beta'] = data['automated_error']['alpha_beta']
    tmp['site_id'] = data['automated_error']['site_id']
    tmp['key'] = np.full(shape=(len(tmp),), fill_value=key)
    # tmp['min_dst'] = np.full(shape=(len(tmp),), fill_value=data['min_dst'])
    # tmp['min_symh'] = np.full(shape=(len(tmp),), fill_value=data['min_symh'])
    tmp['min_bz'] = np.full(shape=(len(tmp),), fill_value=data['min_bz'])
    # tmp['max_kp'] = np.full(shape=(len(tmp),), fill_value=data['max_kp'])
    # tmp['max_ae'] = np.full(shape=(len(tmp),), fill_value=data['max_ae'])
    tmp['max_vx'] = np.full(shape=(len(tmp),), fill_value=data['max_vx'])
    
    # We'll use this in the plots below to color-code the events
    tmp['color'] = i
    
    df_list.append(tmp)

# Combine all the dataframes into one dataframe
if len(df_list) > 0:
    df = pd.concat(df_list)
    df = df.reset_index(drop=True)
    
# With Lucy's update, we need to make Vx max be negative to match older data
df['max_vx'] = - df['max_vx']

# We have all the parameters except alpha and beta. We'll get alpha and beta 
# from the info.extended.csv files.

from os.path import join
info ={}
for key in df.key.unique():
    info[key] = pd.read_csv(join('./SWERVE/info/' + key + '/info.extended.csv'))
    info[key]['site_id'] = info[key]['site_id'].astype(str)

df['alpha'] = np.nan
df['beta']  = np.nan

for i, key in enumerate(df['key']):
    site_id = df['site_id'][i]
    info_df = info[key]
    rows = info_df[info_df['site_id'] == site_id]
    if len(rows['alpha'].unique()) > 0: 
        df.loc[i,'alpha'] = rows['alpha'].unique()[0]
    if len(rows['interpolated_beta'].unique()) > 0: 
        df.loc[i,'beta']  = rows['interpolated_beta'].unique()[0]

# Drop unused variables that we used to extract alpha and beta
# df = df.drop(['site_id'], axis=1)
# df = df.drop(['key'], axis=1)

df.to_pickle('./data/regression_data_gic_max.pkl')
