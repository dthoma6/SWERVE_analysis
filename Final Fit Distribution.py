#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 18 10:53:22 2026

@author: Dean Thomas
"""

#
# This script contains code used to examine the upper 80 percent quantile fit 
# to the SWERVE data. It generalizes the lognormal from site specific alphas 
# and betas to a 20 x 20 grid uniformly covering the alpha-beta plane.  The 
# first thing that we do is define some procedures. The meat of the code is 
# in if __name__ == "__main__":
#

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from os.path import join, basename, dirname
import fortranformat as ff
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import lognorm, gamma, weibull_min, kstest
from scipy.interpolate import RegularGridInterpolator
from os import makedirs
import statsmodels.api as sm
from itertools import chain, combinations
from copy import deepcopy
from scipy.stats import pearsonr

def set_plot_rcParams( fontsize=12, figsize=None ):
    """Set matplotlib rcParams
    
    Inputs:
        fontsize = default font size for text, specified in points
        
        figsize = figure size in inches
        
     Outputs:
        None beyond setting rcParams
    """
    if figsize is None: 
        figsize = [6,6]
    
    plt.rcParams["figure.figsize"] = figsize
    plt.rcParams["figure.dpi"] = 600
    plt.rcParams['axes.grid'] = True
    plt.rcParams['font.size'] = fontsize
    plt.rcParams.update({
        # "text.usetex": True,
        "font.family": "sans-serif",
        "font.sans-serif": "Helvetica",
    })
    return
 
def kp_read():
    """Parses Kp data text file, and stores the data in a pickle file for
    future analyses.  

    Inputs:
        None
                
    Outputs:
        pickle file with parsed Kp solar wind data
    """
    # path to Kp file
    filepath = join("data", "kp.txt" )

    # Format derived from description in https://kp.gfz.de/app/format/Kp_ap_Ap_SN_F107_format.txt
    reader = ff.FortranRecordReader('(I5, 2I3, I6, F8.1, I5, I3, 8F7.3, 8I5, I5, I4, 2F9.1, I2)')
        
    # Names of Kp variables plus datetime generated from Kp variables
    names = ["Year", "Month", "Day", "Days", "Days (mid)", "BSR", "Day in BSR",  
             "Kp1", "Kp2", "Kp3", "Kp4", "Kp5", "Kp6", "Kp7", "Kp8", 
             "ap1", "ap2", "ap3", "ap4", "ap5", "ap6", "ap7", "ap8", 
             "Ap", "SN", "F10.7obs", "F10.7adj", "D", "Datetime"]
    
    # Read Kp date into a list
    with open(filepath, 'r') as file:
        
        # Empty list for data
        kp = [] 
        cnt = 0
    
        # Read Kp data from file
        for line in file:
            if line[0] != '#':
                tmp = reader.read(line)
        
                # Generate datetime from Kp data
                yy = tmp[0] # year
                mm = tmp[1] # month
                dd = tmp[2] # day
        
                if yy > 1994 and yy < 2026:
                    date = datetime(yy, mm, dd, 0, 0, tzinfo=timezone.utc) 
                    tmp.append(date)
            
                    # Append Kp date to list
                    kp.append(tmp)
                    cnt += 1
                    if cnt % 100 == 0: print( 'Processed line: ', cnt )
    
    # Create dataframe with Kp data    
    kpdf = pd.DataFrame( kp, columns = names )
    
    # Save data to pickle file
    base = basename( filepath )
    dire = dirname( filepath )
    newfile = join( dire, base + '.pkl' )
    kpdf.to_pickle( newfile )
    return

def omni_read( year ):
    """Parses OMNI solar wind data text files, and stores the data in a pickle
    file for future analyses.  

    Inputs:
        year = OMNI text file for specified year is read
                
    Outputs:
        pickle file with parsed OMNI solar wind data
    """
    # path to OMNI solar wind file
    filepath = join("data", "omni_min" + str(year) + ".asc.txt" )

    # See comment block above with Fortran format for reading OMNI data
    reader = ff.FortranRecordReader('(2I4,4I3,3I4,2I7,F6.2,I7,8F8.2,4F8.1,F7.2,F9.0,F6.2,2F7.2,F6.1,6F8.2,7I6,F7.3,F5.1)')
        
    # Names of OMNI variables plus datetime generated from OMNI variables
    names = ["Year", "Day", "Hour", "Minute", "ID for IMF spacecraft", 
             "ID for SW Plasma spacecraft", "# of points in IMF averages",
            "# of points in Plasma averages", "Percent interp", "Timeshift, sec", 
            "RMS, Timeshift", "RMS, Phase front normal",
            "Time btwn observations, sec", "Field magnitude average, nT", 
            "Bx, nT (GSE, GSM)", "By, nT (GSE)", "Bz, nT (GSE)",
            "By, nT (GSM)", "Bz, nT (GSM)", "RMS SD B scalar, nT", 
            "RMS SD field vector, nT", "Flow speed, km/s", "Vx Velocity, km/s, GSE",
            "Vy Velocity, km/s, GSE", "Vz Velocity, km/s, GSE", "Proton Density, n/cc", 
            "Temperature, K", "Flow pressure, nPa", "Electric field, mV/m", 
            "Plasma beta", "Alfven mach number", "X(s/c), GSE, Re", 
            "Y(s/c), GSE, Re", "Z(s/c), GSE, Re","BSN location, Xgse, Re", 
            "BSN location, Ygse, Re", "BSN location, Zgse, Re", "AE-index, nT", 
            "AL-index, nT", "AU-index, nT", "SYM/D index, nT", "SYM/H index, nT", 
            "ASY/D index, nT", "ASY/H index, nT", "Na/Np Ratio", 
            "Magnetosonic mach number", "Datetime"]
    
    # Read OMNI date into a list
    with open(filepath, 'r') as file:
        
        # Empty list for data
        omni = [] 
        cnt = 0
    
        # Read OMNI data from file
        for line in file:
            tmp = reader.read(line)
    
            # Generate datetime from OMNI data
            yy = tmp[0] # year
            dd = tmp[1] # day
            hh = tmp[2] # hour
            mm = tmp[3] # minute
    
            date = datetime(yy, 1, 1, 0, 0, tzinfo=timezone.utc) + \
                    timedelta( days=dd-1, hours=hh, minutes=mm )
            tmp.append(date)
    
            # Append OMNI date to list
            omni.append(tmp)
            cnt += 1
            if cnt % 10000 == 0: print( 'Processed line: ', cnt )
    
    # Create dataframe with OMNI data    
    omnidf = pd.DataFrame( omni, columns = names )
    
    # Change fill values to NaNs
    omnidf.loc[omnidf['ID for IMF spacecraft']          == 99,  'ID for IMF spacecraft'] = np.nan
    omnidf.loc[omnidf['ID for SW Plasma spacecraft']    == 99,  'ID for SW Plasma spacecraft'] = np.nan
    omnidf.loc[omnidf['# of points in IMF averages']    == 999, '# of points in IMF averages'] = np.nan
    omnidf.loc[omnidf['# of points in Plasma averages'] == 999, '# of points in Plasma averages'] = np.nan
    omnidf.loc[omnidf['Percent interp'] == 999,    'Percent interp'] = np.nan
    omnidf.loc[omnidf['Timeshift, sec'] == 999999, 'Timeshift, sec'] = np.nan
    omnidf.loc[omnidf['RMS, Timeshift'] == 999999, 'RMS, Timeshift'] = np.nan
    omnidf.loc[omnidf['RMS, Phase front normal']     == 99.99,   'RMS, Phase front normal'] = np.nan
    omnidf.loc[omnidf['Time btwn observations, sec'] == 9999999, 'Time btwn observations, sec'] = np.nan
    omnidf.loc[omnidf['Field magnitude average, nT'] == 9999.99, 'Field magnitude average, nT'] = np.nan
    omnidf.loc[omnidf['Bx, nT (GSE, GSM)'] == 9999.99, 'Bx, nT (GSE, GSM)'] = np.nan
    omnidf.loc[omnidf['By, nT (GSE)']      == 9999.99, 'By, nT (GSE)'] = np.nan
    omnidf.loc[omnidf['Bz, nT (GSE)']      == 9999.99, 'Bz, nT (GSE)'] = np.nan
    omnidf.loc[omnidf['By, nT (GSM)']      == 9999.99, 'By, nT (GSM)'] = np.nan
    omnidf.loc[omnidf['Bz, nT (GSM)']      == 9999.99, 'Bz, nT (GSM)'] = np.nan
    omnidf.loc[omnidf['RMS SD B scalar, nT']     ==	9999.99, 'RMS SD B scalar, nT'] = np.nan                
    omnidf.loc[omnidf['RMS SD field vector, nT'] ==	9999.99, 'RMS SD field vector, nT'] = np.nan
    # Flow speed, km/s no fill value listed in comment block above
    omnidf.loc[omnidf['Vx Velocity, km/s, GSE'] == 99999.9, 'Vx Velocity, km/s, GSE'] = np.nan
    omnidf.loc[omnidf['Vy Velocity, km/s, GSE'] == 99999.9, 'Vy Velocity, km/s, GSE'] = np.nan
    omnidf.loc[omnidf['Vz Velocity, km/s, GSE'] == 99999.9, 'Vz Velocity, km/s, GSE'] = np.nan
    omnidf.loc[omnidf['Proton Density, n/cc'] == 999.99,  'Proton Density, n/cc'] = np.nan
    omnidf.loc[omnidf['Temperature, K']       == 9999999.,'Temperature, K'] = np.nan
    omnidf.loc[omnidf['Flow pressure, nPa']   ==	99.99,    'Flow pressure, nPa'] = np.nan		
    omnidf.loc[omnidf['Electric field, mV/m'] ==	999.99,   'Electric field, mV/m'] = np.nan
    omnidf.loc[omnidf['Plasma beta']          ==	999.99,   'Plasma beta'] = np.nan
    omnidf.loc[omnidf['Alfven mach number']   ==	999.9,    'Alfven mach number'] = np.nan
    omnidf.loc[omnidf['X(s/c), GSE, Re'] == 9999.99, 'X(s/c), GSE, Re'] = np.nan
    omnidf.loc[omnidf['Y(s/c), GSE, Re'] == 9999.99, 'Y(s/c), GSE, Re'] = np.nan
    omnidf.loc[omnidf['Z(s/c), GSE, Re'] == 9999.99, 'Z(s/c), GSE, Re'] = np.nan
    omnidf.loc[omnidf['BSN location, Xgse, Re'] == 9999.99, 'BSN location, Xgse, Re'] = np.nan
    omnidf.loc[omnidf['BSN location, Ygse, Re'] == 9999.99, 'BSN location, Ygse, Re'] = np.nan
    omnidf.loc[omnidf['BSN location, Zgse, Re'] == 9999.99, 'BSN location, Zgse, Re'] = np.nan
    omnidf.loc[omnidf['AE-index, nT'] == 99999, 'AE-index, nT'] = np.nan
    omnidf.loc[omnidf['AL-index, nT'] == 99999, 'AL-index, nT'] = np.nan
    omnidf.loc[omnidf['AU-index, nT'] == 99999, 'AU-index, nT'] = np.nan
    omnidf.loc[omnidf['SYM/D index, nT'] == 99999, 'SYM/D index, nT'] = np.nan
    omnidf.loc[omnidf['SYM/H index, nT'] == 99999, 'SYM/H index, nT'] = np.nan
    omnidf.loc[omnidf['ASY/D index, nT'] == 99999, 'ASY/D index, nT'] = np.nan
    omnidf.loc[omnidf['ASY/H index, nT'] == 99999, 'ASY/H index, nT'] = np.nan
    omnidf.loc[omnidf['Na/Np Ratio']     == 9.999, 'Na/Np Ratio'] = np.nan
    omnidf.loc[omnidf['Magnetosonic mach number'] == 99.9, 'Magnetosonic mach number'] = np.nan
        
    # Save data to pickle file
    base = basename( filepath )
    dire = dirname( filepath )
    newfile = join( dire, base + '.pkl' )
    omnidf.to_pickle( newfile )
    return

def find_bz_vx():
    """Search OMNI and Kp pickle files to finds min Bz and max Vx during periods 
    when Kp >= 8.  

    Inputs:
        None other than pickle files read below
        
    Outputs:
        Dataframe with beginning timestamp, min Bz, and max Vx during storm
    """

    # Read Kp and OMNI pickle files
    filepath = join("data", "kp.txt.pkl" )
    kpdf = pd.read_pickle( filepath )
    
    filepath = join("data", 'omni.pkl')
    omnidf = pd.read_pickle( filepath ) 
    
    # We have 8 Kp entries per day. So each Kp entry covers 3 hours
    
    # Used to keep track of consecutive 3 hour periods with Kp >= 8
    last = False     # True if last period was Kp >= 8
    timelast = None  # Time for first period with Kp >= 8
    trip8 = False    # Used if threshold is < 8, to make sure we reach 8
    
    # Storage for results
    dates = []
    bzs = []
    vxs = []
    periods =[] # Used to verify that we're grouping the proper Kp 3-hr windows
                # We should see consecutive windows 
    
    # Loop through entries in Kp dataframe
    for i in range(len(kpdf)):
    
        # Each line in Kp dataframe is for one day
        tmpdate = kpdf['Datetime'][i] 
        
        # 8 Kp values/day
        for j in range(8):
            # If Kp >= 8, we want to record Bz and Vx
            # but we start at Kp >= 6 to catch the beginning and end of storm
            if kpdf['Kp'+str(j+1)][i] >= 6.:
                # Get data from OMNI which has Bz and Vx values
                tmpstr = tmpdate + timedelta( hours=3*j, minutes=0 )
                tmpend = tmpdate + timedelta( hours=3*(j+1), minutes=0 ) 
                mask = (omnidf['Datetime'] > tmpstr) & (omnidf['Datetime'] <= tmpend)
                tmpdf = omnidf.loc[mask]
                
                Vx = tmpdf['Vx Velocity, km/s, GSE'].min() # Max mag Vx is most neg. Vx
                Bz = tmpdf['Bz, nT (GSE)'].min()
                
                if kpdf['Kp'+str(j+1)][i] >= 8.: trip8 = True
                
                # If previous period had Kp < 8
                if not last:
                    Vxlast = Vx
                    Bzlast = Bz
                    timelast = tmpdate
                else:
                # If previous period had Kp >= 8
                    Vxlast = np.nanmin( [Vxlast, Vx] )
                    Bzlast = np.nanmin( [Bzlast, Bz] )
                    
                last = True
                periods.append(j)
                
            # If Kp < 8, we output the previous Bz and Vx values
            # if timelast tells us we were previously above 8
            else:
                if timelast is not None and trip8:
                    if not np.isnan(Bzlast) and not np.isnan(Vxlast):
                        print(timelast, Bzlast, Vxlast, periods)
                        dates.append(timelast)
                        bzs.append(Bzlast)
                        vxs.append(Vxlast)
    
                timelast = None
                last = False
                trip8 = False
                periods = []
           
    # Create dataframe with results
    results = pd.DataFrame({'Datetime': dates, 'Bz min': bzs, 'Vx max': vxs})
    print(results)
    
    return results

def calculate_GICmax_upper( alpha, beta, data ):
    """Calculates GICmax using the unstandardized equation with alpha, beta,
    and min Bz and max Vx during periods when Kp >= 8.  This version is
    based on a quantile regression giving the upper 80% bound.

    Inputs:
        alpha, beta = NERC scaling factors 
        
        data = numpy array of paired min Bz and max Vx values
        
    Outputs:
        GICmax values for each pair in data
        
    """
    # Calculate log10(GICmax)
    Bzmin = data['Bz min'].values
    Vxmax = data['Vx max'].values
     
    # 80% quantile
    log10GICmax = 1.597e+00 + 7.605e-02*Bzmin + 5.114e-01*beta \
        - 8.607e-02*beta**2 + 1.121e-03*Bzmin**2 - 4.700e-02*alpha*Bzmin \
        + 1.728e-03*alpha*Vxmax

    return 10**log10GICmax


def mylognorm( x, shape, loc, scale ):
    """Independent implementation of lognorm. Used to verify I have
    the correct labeling of shape, loc, and scale. scipy documentation is 
    not clear

    Inputs:
        x = values at which to find lognormal value
        
        shape, loc, scale = lognormal parameters
        
    Outputs:
        ans = lognormal value for each x value
        
    """
    
    s2pi = 2.506628275
    y = x - loc
    ans = 1/(shape * y * s2pi) * np.exp( - (np.log(y/scale))**2/(2 * shape**2))
    
    return ans

def backward_stepwise_selection(df, target_column, alpha=0.05):
    """Performs backward elimination on a dataframe based on p-values.

    Inputs:
        df  = dataframe with both features and target.
        target_column =  name of the dependent variable (Y).
        alpha = Significance level threshold for retaining a feature.

    Returns:
        model = final fitted statsmodels OLS model object.
        features = list of the final selected features.
    """
    # Separate predictors (X) and target (y)
    y = df[target_column]
    features = [col for col in df.columns if col != target_column]

    while len(features) > 0:
        # statsmodels OLS doesn't include an intercept by default; we add one
        X_with_constant = sm.add_constant(df[features])

        # Fit the OLS model
        model = sm.OLS(y, X_with_constant).fit()

        # Extract p-values, ignoring the intercept ('const') for elimination
        p_values = model.pvalues.drop("const", errors="ignore")

        # Find the feature with the maximum p-value
        max_p_value = p_values.max()

        if max_p_value > alpha:
            # Identify and remove the worst performing feature
            excluded_feature = p_values.idxmax()
            features.remove(excluded_feature)
            print(
                f"Removed '{excluded_feature}' (p-value: {max_p_value:.4f})"
            )
        else:
            # All remaining features are below the significance threshold
            break

    # Final fit with the chosen features
    X_final = sm.add_constant(df[features])
    final_model = sm.OLS(y, X_final).fit()

    return final_model, features
    
def best_subset_aic(y_train, X_train):
    """Perform best subset elimination to find the best set of variables 
    for fit. In this process, we create every possible combination of 
    equations (see powerset below).  We identify the one-parameter equation
    with the highest R2, the two-parameter equation with the highest R2, etc.
    We then look to see which of these equations have the smallest AICc.
    
    Inputs:
        X = x training data

        y = y training data
        
      Outputs:
        bestr2 = dict of R2 for each OLS fit, key is number of variables in equation
            
        names = dict of names of variables in each OLS fit, key is number of 
            variables in equation
        
        aics = dict of AIC for best fit, key is number of variables in equation
        
        models = dict of OLS fits for best fit, key is number of variables in equation
        
        X_data = dict of X training data used for best fits, includes only variables used
            in the final fit, key is number of variables in equation
            
    """
    # All possible combinations of variables
    def powerset(iterable):
        s = list(iterable)
        return chain.from_iterable(combinations(s, r) for r in range(1, len(s)+1))

    combos = powerset( list(range(0,X_train.shape[1]))  )
    
    # Setup storage for the results 
    # Best fit is fit with highest R2
    bestr2  ={} # best R2
    names   ={} # variables in best fit
    aics    ={} # AIC for best fit
    models  ={} # model for best fit
    X_data  ={} # independent data for best fit
    
    # Number of samples, used to get AICc below
    n = len(y_train)
    
    # Loop thru all possible combinations
    for combo in combos:
        # Extract out the independent variables for this fit
        X_small = X_train.iloc[:,list(combo)]
    
        # Fit equation
        fit = sm.OLS(y_train, X_small).fit()  
    
        # Collect metrics if this fit has the best R2 for type of equation
        # e.g., use len(combo) to determine if the equation has 1 variable, 
        # 2 variables, etc.
        r2 = fit.rsquared
        l  = len(combo)
    
        # If this is the best fit for this length of equation, store the data
        if l in bestr2:
            if r2 > bestr2[l]:
                bestr2[l] = r2
                aics[l]   = fit.aic + 2*(l**2 + l)/(n-l-1) #AICc
                names[l]  = X_small.columns
                models[l] = fit
                X_data[l] = X_small
        else:
            bestr2[l] = r2
            aics[l]   = fit.aic + 2*(l**2 + l)/(n-l-1) #AICc
            names[l]  = X_small.columns
            models[l] = fit
            X_data[l] = X_small

    return bestr2, names, aics, models, X_data

if __name__ == "__main__":
    
    # Preprocess the Kp and OMNI datafiles.  Convert them to pickle files. 
    # We use the data below to find all storms with a Kp>=8.
    if False:
        kp_read()
        
        frames = []
        for i in range(31):
            omni_read( 1995 + i )
            frames.append( 'omni_min' + str( 1995 + i ) + '.asc.txt.pkl')
    
        omnidf = pd.DataFrame()
        for frame in frames:
            print(frame)
            fdf = pd.read_pickle( join("data", frame ) )
            omnidf = pd.concat( [omnidf, fdf] )
            
        omnidf.to_pickle( join("data", 'omni.pkl') ) 

    # Determine min Bz and max Vx for all Kp >= 8 storms in OMNI database    
    if False:
        storms = find_bz_vx()
        storms.to_pickle( join("data", 'kp8storms.pkl') )
    else:
        storms = pd.read_pickle( join("data", 'kp8storms.pkl') )
 
    # Create directory for plots
    makedirs('./siteplots/', exist_ok=True)

    #######################################
    
    # We know the GIC_max predictions from the quantile regression 
    # have a lognormal distribution.  We want to know how the distribution
    # changes as we vary the site (aka alpha and beta).  So we systematically
    # vary alpha and beta.  We create a NUM x NUM grid of alpha and beta
    # values.  Calculate GIC_max for each value.  One GIC_max for each 
    # storm with a KP >=8.  This gives us 39 GIC_max values, one for each storm.
    # We fit a lognormal to the GIC_max values. One lognormal for each alpha, beta pair. 
    #
    # We plot the results below, and fit equations to the lognormal parameters to
    # find the lognormal distribution for any arbitrary alpha and beta  
    
    NUM=20
    # Uniformly cover alphas and betas seen in the SWERVE data
    alphas = np.linspace( 0.05, 0.71, NUM )
    betas = np.linspace( 0.07, 3.15, NUM )
    samples = len(storms)
    
    # Storage for the alphas, betas, and lognormal parameters (shape, location,
    # and scale). Need storage for the NUM x NUM values that we will collect
    alfs = []
    bets =[]
    shapes = []
    locs = []
    scales = []
    
    # Calculate GIC_maxs for each alpha beta pair, and fit lognormal
    for i in range(len(alphas)):
        for j in range(len(betas)):
            alpha = alphas[i]
            beta = betas[j]        
        
            GICmaxs = calculate_GICmax_upper(alpha, beta, storms)
           
            lshape,lloc,lscale = lognorm.fit(GICmaxs)
            shapes.append(lshape)
            locs.append(lloc)
            scales.append(lscale)
            alfs.append(alpha)
            bets.append(beta)
    
    # Put shapes, locs, scales into a dataframe. We can interpolate across
    # this data to estimate shape, loc, scale for any arbitrary alpha and beta
    
    datas = pd.DataFrame()
    datas['alpha'] = alfs
    datas['beta'] = bets
    datas['shape'] = shapes
    datas['loc'] = locs
    datas['scale'] = scales
    datas.to_pickle( join("data", 'interpolate.pkl') )

    # 3D panel plot showing shape, loc, and scale grids
    
    set_plot_rcParams( fontsize=10, figsize=(12,5) )   
    fig = plt.figure()
    ax = fig.add_subplot(1, 3, 1, projection='3d')
    ax.scatter3D(alfs, bets, shapes)
    ax.set_xlabel(r'$\alpha$', labelpad=5)
    ax.set_ylabel(r'$\beta$', labelpad=5)
    ax.set_zlabel('Shape', labelpad=7)
    ax.set_box_aspect(aspect=None, zoom=0.85)
    # ax.set_title('Shape')
    ax = fig.add_subplot(1, 3, 2, projection='3d')
    ax.scatter3D(alfs, bets, locs)
    ax.set_xlabel(r'$\alpha$', labelpad=5)
    ax.set_ylabel(r'$\beta$', labelpad=5)
    ax.set_zlabel('Location')
    ax.set_box_aspect(aspect=None, zoom=0.85)
    # ax.set_title('Location')
    ax = fig.add_subplot(1, 3, 3, projection='3d')
    ax.scatter3D(alfs, bets, scales)
    ax.set_xlabel(r'$\alpha$', labelpad=5)
    ax.set_ylabel(r'$\beta$', labelpad=5)
    ax.set_zlabel('Scale')
    ax.set_box_aspect(aspect=None, zoom=0.85)
    # ax.set_title('Scale')
    fig.tight_layout()
    fig.savefig( join( './siteplots/', 'params.png' ))
    
    # 2D panel plot showing how lognormal distribution changes as shape, loc
    # and scale are changed one at a time.
    
    shape_max = np.max(shapes)
    shape_min = np.min(shapes)
    loc_max   = np.max(locs)
    loc_min   = np.min(locs)
    scale_max = np.max(scales)
    scale_min = np.min(scales)
    # Fit lognormal, gamma, and Weibull to see which is best
    # Use a K-S test to see which distribution is best fit
    # data = np.linspace(min(GICmaxs), max(GICmaxs), 1000)
    # data = np.linspace(min(GICmaxs), 100, 1000)
    data = np.linspace(1, 100, 1000)

    # Vary shape, loc, and scale around the midpoint so we can see
    # how change to the three parameters affect the lognormal distribution
      
    # Point in the middle of the 20x20 grid
    shape_mid = datas['shape'][189]
    loc_mid   = datas['loc'][189]
    scale_mid = datas['scale'][189]

    # Vary lognormals, one parameter at a time
    # Max and min shape
    logscalemax = lognorm.pdf(data, 
                       shape_max,
                       loc_mid, 
                       scale_mid )
           
    logscalemin = lognorm.pdf(data, 
                       shape_min,
                       loc_mid, 
                       scale_mid )
           
    # Max and min loc
    loglocmax = lognorm.pdf(data, 
                       shape_mid,
                       loc_max, 
                       scale_mid )
           
    loglocmin = lognorm.pdf(data, 
                       shape_mid,
                       loc_min, 
                       scale_mid )
           
    # Max and min scale
    logshapemax = lognorm.pdf(data, 
                       shape_mid,
                       loc_mid, 
                       scale_max )
           
    logshapemin = lognorm.pdf(data, 
                       shape_mid,
                       loc_mid, 
                       scale_min )

    # Plot results in panel plot
    set_plot_rcParams( fontsize=10, figsize=(12,5) )   
    fig = plt.figure()
    ax = fig.add_subplot(1, 3, 1)
    ax.plot(data, logshapemax, linestyle='-', label='Shape Large')
    ax.plot(data, logshapemin, linestyle=':', label='Shape Small')
    ax.set_xlabel(r"Upper 80% bound $|\text{GIC}|_{max}$ [A]")
    ax.set_ylabel("Density")
    ax.legend()

    ax = fig.add_subplot(1, 3, 2)
    ax.plot(data, loglocmax, linestyle='-', label='Location Large')
    ax.plot(data, loglocmin, linestyle=':', label='Location Small')
    ax.set_xlabel(r"Upper 80% bound $|\text{GIC}|_{max}$ [A]")
    ax.set_ylabel("Density")
    ax.legend()

    ax = fig.add_subplot(1, 3, 3)
    ax.plot(data, logscalemax, linestyle='-', label='Scale Large')
    ax.plot(data, logscalemin, linestyle=':', label='Scale Small')
    ax.set_xlabel(r"Upper 80% bound $|\text{GIC}|_{max}$ [A]")
    ax.set_ylabel("Density")
    ax.legend()

    fig.tight_layout()
    fig.savefig( join( './siteplots/', 'lognormals.png' ))           
          
    #######################################
    
    # Fit OLS equations to the shape, loc, and scale grids using best subset
    # elimination
    
    datas['alpha2'] = datas['alpha'] * datas['alpha']
    datas['beta2']  = datas['beta'] * datas['beta']
    datas['alpha x beta'] = datas['alpha'] * datas['beta']    
    
    y_shape = datas[['shape']]
    y_loc   = datas[['loc']]
    y_scale = datas[['scale']]
    X_train = datas[['alpha', 'beta', 'alpha2', 'beta2', 'alpha x beta']]
    X_train = sm.add_constant(X_train)

    
    print()
    print( 'Results from best subset elimination for shape...')
    print()
    shapebestr2, shapenames, shapeaics, shapemodels, X_shapemodels = best_subset_aic(y_shape, 
                                                                deepcopy(X_train))

    # Plot AIC fit metrics
    fig, ax = plt.subplots(1,2, figsize=(9,4.5))
    
    ax[0].scatter( shapebestr2.keys(), shapeaics.values(), s=5)
    ax[0].set_xticks( (1,2,3,4,5,6) )
    ax[0].set_ylabel(r'AICc')
    ax[0].set_xlabel(r'Number of Parameters for Shape')
    
    ax[1].scatter( shapebestr2.keys(), shapebestr2.values(), s=5)
    ax[1].set_xticks( (1,2,3,4,5,6) )
    ax[1].set_ylim([0,1])
    ax[1].set_ylabel(r'$\text{R}^2$')
    ax[1].set_xlabel(r'Number of Parameters')
    
    fig.savefig( join( 'siteplots', 'shapeaicmetrics.png' ) )

    SHAPE_MODEL = 3

    print()
    print(shapemodels[SHAPE_MODEL].summary())

    # Pearson correlation coefficient
    y_shapemodel = shapemodels[SHAPE_MODEL].predict(X_shapemodels[SHAPE_MODEL])
    r = pearsonr(y_shape['shape'].values, y_shapemodel)
    print()
    print('r: %.2f' % r[0])
    print('r p-value: %e' % r[1] )

    # print out the equation in LaTex to include in report
    print()
    print( f'AIC best subset equation, {SHAPE_MODEL} variables:')
    print()
    coeff = shapemodels[SHAPE_MODEL].params
    s=r'shape = '
    for k in coeff.keys():
        s = s + r' + %.3f ' % coeff[k] + k
    print(s)

    print()
    print( 'Results from best subset elimination for loc...')
    print()
    locbestr2, locnames, locaics, locmodels, X_locmodels = best_subset_aic(y_loc, 
                                                                deepcopy(X_train))

    # Plot AIC fit metrics
    fig, ax = plt.subplots(1,2, figsize=(9,4.5))
    
    ax[0].scatter( locbestr2.keys(), locaics.values(), s=5)
    ax[0].set_xticks( (1,2,3,4,5,6) )
    ax[0].set_ylabel(r'AICc')
    ax[0].set_xlabel(r'Number of Parameters for Location')
    
    ax[1].scatter( locbestr2.keys(), locbestr2.values(), s=5)
    ax[1].set_xticks( (1,2,3,4,5,6) )
    ax[1].set_ylim([0,1])
    ax[1].set_ylabel(r'$\text{R}^2$')
    ax[1].set_xlabel(r'Number of Parameters')
    
    fig.savefig( join( 'siteplots', 'locaicmetrics.png' ) )

    LOC_MODEL = 6

    print()
    print(locmodels[LOC_MODEL].summary())

    # Pearson correlation coefficient
    y_locmodel = locmodels[LOC_MODEL].predict(X_locmodels[LOC_MODEL])
    r = pearsonr(y_loc['loc'].values, y_locmodel)
    print()
    print('r: %.2f' % r[0])
    print('r p-value: %e' % r[1] )

    # print out the equation in LaTex to include in report
    print()
    print( f'AIC best subset equation, {LOC_MODEL} variables:')
    print()
    coeff = locmodels[LOC_MODEL].params
    s=r'loc = '
    for k in coeff.keys():
        s = s + r' + %.3f ' % coeff[k] + k
    print(s)

    print()
    print( 'Results from best subset elimination for scale...')
    print()
    scalebestr2, scalenames, scaleaics, scalemodels, X_scalemodels = best_subset_aic(y_scale, 
                                                                deepcopy(X_train))

    # Plot AIC fit metrics
    fig, ax = plt.subplots(1,2, figsize=(9,4.5))
    
    ax[0].scatter( scalebestr2.keys(), scaleaics.values(), s=5)
    ax[0].set_xticks( (1,2,3,4,5,6) )
    ax[0].set_ylabel(r'AICc')
    ax[0].set_xlabel(r'Number of Parameters for Scale')
    
    ax[1].scatter( scalebestr2.keys(), scalebestr2.values(), s=5)
    ax[1].set_xticks( (1,2,3,4,5,6) )
    ax[1].set_ylim([0,1])
    ax[1].set_ylabel(r'$\text{R}^2$')
    ax[1].set_xlabel(r'Number of Parameters')
    
    fig.savefig( join( 'siteplots', 'scaleaicmetrics.png' ) )

    SCALE_MODEL = 6

    print()
    print(scalemodels[SCALE_MODEL].summary())

    # Pearson correlation coefficient
    y_scalemodel = scalemodels[SCALE_MODEL].predict(X_scalemodels[SCALE_MODEL])
    r = pearsonr(y_scale['scale'].values, y_scalemodel)
    print()
    print('r: %.2f' % r[0])
    print('r p-value: %e' % r[1] )

    # print out the equation in LaTex to include in report
    print()
    print( f'AIC best subset equation, {SCALE_MODEL} variables:')
    print()
    coeff = scalemodels[SCALE_MODEL].params
    s=r'scale = '
    for k in coeff.keys():
        s = s + r' + %.3f ' % coeff[k] + k
    print(s)

    #######################################

    if True:
        # We use the fitted lognormal parameters to model what happens
        # at each site in the nine storm database that Lucy created.
        #
        # We combine these with the min Bz and max Vx for all Kp >= 8 storms in
        # OMNI database that we collected at the very beginning.  This will give
        # us GICmax distributions for the last 30 years of data
        
        # Get data on all sites in Lucy's data
        ninedf = pd.read_pickle('./data/regression_data_gic_max.pkl')
        site_ids = ninedf['site_id'].unique()
        
        # NOTE: the above overcounts the number of unique sites.  Per an email from
        # Lucy...
        #
        # Hi, Dean!
    
        # I've gone over the data you used for your GIC paper to try and remember 
        # what duplicates I was talking about in my original comment. Since there are 
        # only TVA data for the May 2024 storm, which I have already accounted for 
        # duplicates for, there are no duplicate sites in the data. This means you 
        # don't have to redo analysis (yay!).
        
        # However, in your count of unique sites, you may still be over counting 
        # since my code for the May 2024 storm takes the TVA site out of a NERC-TVA 
        # site pair. So, for example, you use site 10197 for the 2021-11-03 storm, 
        # which is the NERC code for Sullivan. As such, I'm not sure you can consider 
        # it a unique site. I've included a list of all the duplicates I know below:
        # '10197':'Sullivan',
        # '10204':'Shelby',
        # '10208':'Rutherford',
        # '10203':'Raccoon Mountain',
        # '10212':'Pinhook',
        # '10201':'Montgomery',
        # '10660':'Gleason',
        # '10200':'East Point',
        # '10207':'Bull Run'
        
        # Hopefully this helps, but let me know if you have more questions.
        
        # -Lucy
    
        # Storage for stats of observed GIC_max percentiles
        stats = []
        
        # Storage on how many sites have lognormal, gamma, or weibull
        # distributions that pass the K-S test
        good_lognormal = 0
        good_gamma     = 0
        good_weibull   = 0
        max_gic        = 0
        
        # Create interpolators for shape, loc, scale
        # Used as a double-check on regression results
        shapeinterp = RegularGridInterpolator((alphas,betas), np.array(shapes).reshape(NUM,NUM))
        locinterp   = RegularGridInterpolator((alphas,betas), np.array(locs).reshape(NUM,NUM))
        scaleinterp = RegularGridInterpolator((alphas,betas), np.array(scales).reshape(NUM,NUM))

        # Storage for lognormal parameters from interpolated data 
        interpshape      = np.zeros(len(site_ids))
        interploc        = np.zeros(len(site_ids))
        interpscale      = np.zeros(len(site_ids))
        # Storage for lognormal parameters from OLS fits
        regressionshape  = np.zeros(len(site_ids))
        regressionloc    = np.zeros(len(site_ids))
        regressionscale  = np.zeros(len(site_ids))
        
        # Create directory for plots
        makedirs('./siteplots/', exist_ok=True)
        
        set_plot_rcParams( figsize=(6,4) )   
    
        # Loop thru all sites in Lucy's data
        for i in range(len(site_ids)):
            site_id = site_ids[i]
            site = ninedf.loc[ninedf['site_id'] == site_id]
            site = site.reset_index()
            alpha = site['alpha'][0]
            beta = site['beta'][0]
            
            # Calculate GICmax values using the Kp >= 8 storms
            GICmaxs = calculate_GICmax_upper(alpha, beta, storms)
            print('Max GIC: ', max(GICmaxs))
            max_gic += max(GICmaxs)
           
            # On plot draw lognormal, gamma, and Weibull curves.
            # Use a K-S test to see which distribution is best fit
            data = np.linspace(1, 100, 1000)
    
            lshape,lloc,lscale = lognorm.fit(GICmaxs)
            logpdf = lognorm.pdf(data, lshape, lloc, lscale)
    
            gshape,gloc,gscale = gamma.fit(GICmaxs)
            gammapdf = gamma.pdf(data, gshape, gloc, gscale)
           
            wshape,wloc,wscale = weibull_min.fit(GICmaxs)
            weibullpdf = weibull_min.pdf(data, wshape, wloc, wscale)
            
            print( i, alpha, beta )
            d_stat, p_val = kstest(GICmaxs, 'lognorm', args=(lshape, lloc, lscale))
            if p_val > 0.05: good_lognormal += 1
            print(f"Lognormal K-S p-value: {p_val:.4f}")
            d_stat, p_val = kstest(GICmaxs, 'gamma', args=(gshape, gloc, gscale))
            if p_val > 0.05: good_gamma += 1
            print(f"Gamma K-S p-value: {p_val:.4f}")
            d_stat, p_val = kstest(GICmaxs, 'weibull_min', args=(wshape, wloc, wscale))
            if p_val > 0.05: good_weibull += 1
            print(f"Weibull Min K-S p-value: {p_val:.4f}")
            
            # Estimate lognorm using interpolated shape, loc, and scale
            # to visually compare to fit lognormal from above
            #
            # Yes, I could have used the scipy call, but wanted to double check
            # that we had the lognormal parameters correct.
            #

            # mylog2 = mylognorm(data, shapeinterp([alpha,beta])[0],
            #                    locinterp([alpha,beta])[0], scaleinterp([alpha,beta])[0])
            
            # interpshape[i]  = shapeinterp([alpha,beta])[0]
            # interploc[i]    = locinterp([alpha,beta])[0]
            # interpscale[i]  = scaleinterp([alpha,beta])[0]
            
            # Estimate lognormal using fitted curves from best subset elimination
            regressionshape[i]  = shapemodels[SHAPE_MODEL].predict([1,alpha,alpha**2])[0]
            regressionloc[i]    = locmodels[LOC_MODEL].predict([1,alpha,beta,alpha**2,beta**2,alpha*beta])[0]
            regressionscale[i]  = scalemodels[SCALE_MODEL].predict([1,alpha,beta,alpha**2,beta**2,alpha*beta])[0]

            regressionlog = lognorm.pdf(data, 
                               regressionshape[i],
                               regressionloc[i], 
                               regressionscale[i])
            
            print( regressionshape[i], regressionloc[i], regressionscale[i])
            print()

            # Plot results
            plt.figure(figsize=(10, 6))
            sns.histplot(GICmaxs, kde=False, color="skyblue", stat="density")
            plt.plot(data, logpdf, label='Lognormal Fit')
            ylims = plt.ylim()
            # plt.plot(data, gammapdf, label='Gamma Fit')
            # plt.plot(data, weibullpdf, label='Weibull Fit')
            # plt.plot(data, mylog2, linestyle=':', label='Lognormal Interpolation')
            plt.plot(data, regressionlog, linestyle='-.', label='Lognormal Regression')
            for j in range(len(site)):
                # plt.axvline(x=site['gic_max'][j], color='grey', linestyle='--')
                stats.append( lognorm.cdf(site['gic_max'][j], s=lshape, loc=lloc, scale=lscale) )
            plt.ylim(ylims)
            plt.xlim((0,100)) # Upper quantile can give some huge GICs
            
            plt.title("Site: " + str(site_id) + r"   $\alpha$:" + f"{alpha:.4f}" + \
                      r"   $\beta$:" + f"{beta:.4f}")
            plt.xlabel(r"Upper 80% bound $|\text{GIC}|_{max}$ [A]")
            plt.ylabel("Density")
            plt.legend()
            # plt.show()
            filename = str(site_id).replace(" ", "_") + '.png'
            plt.savefig( join( './siteplots/', filename ))
                    
        # plt.figure(figsize=(10, 6))
        # sns.histplot(stats, kde=False, color="skyblue", stat="density")
        # plt.xlabel(r"Observed $|GIC|_{max}$ Percentile")
        # plt.ylabel("Density")
        # plt.savefig( join( './siteplots/', 'obs_percentiles_upper.png' ))
        
        # plt.figure(figsize=(6, 6))
        # plt.scatter(interpshape, regressionshape)
        # plt.xlabel(r"Interpolation Shape")
        # plt.ylabel("Regression Shape")
        # plt.savefig( join( './siteplots/', 'shape.png' ))

        # plt.figure(figsize=(6, 6))
        # plt.scatter(interploc, regressionloc)
        # plt.xlabel(r"Interpolation Location")
        # plt.ylabel("Regression Location")
        # plt.savefig( join( './siteplots/', 'loc.png' ))

        # plt.figure(figsize=(6, 6))
        # plt.scatter(interpscale, regressionscale)
        # plt.xlabel(r"Interpolation Scale")
        # plt.ylabel("Regression Scale")
        # plt.savefig( join( './siteplots/', 'scale.png' ))

        # Provide results on number of fits that pass K-S test
        print( 'Out of ', len(site_ids), ' sites')
        print( 'lognormals with p-value > 0.05: ', good_lognormal )
        print( 'gammas with p-value > 0.05: ', good_gamma )
        print( 'weibulls with p-value > 0.05: ', good_weibull )
        print()
        print( 'Avg. max GIC: ', max_gic/len(site_ids) )
    
        # Get statistics on quantile regression equation.  Are 80% of the GICmax
        # values from the 9 storms less than the prediction from the quantile 
        # regression
    
        ninedf = pd.read_pickle( './data/regression_data_gic_max.pkl' )
        
        # Idiot check the results, we should see about 80% of results below
        # 80% upper bound
        ninedf.columns = ['gic_max', 'site_id', 'key', 'Bz min', 'Vx max', 'color', 'alpha',
               'beta']
        
        stats_nine = []
        delta_nine = []
        
        for i in range(len(ninedf)):
            alpha  = ninedf['alpha'][i]
            beta   = ninedf['beta'][i]
            gic    = ninedf['gic_max'][i]
            data   = ninedf.iloc[i].to_frame().T
            gicmax = calculate_GICmax_upper(alpha, beta, data)
            stats_nine.append( gic < gicmax )
            delta_nine.append( gic - gicmax )
            
        stats9 = np.array(stats_nine)
        print( 'Percentage sites below quantile regression estimate: ', stats9.sum()/len(stats9))
        delta9 = np.array( delta_nine )

        plt.figure(figsize=(10, 6))
        sns.histplot(delta9, kde=False, color="skyblue", stat="density")
        plt.xlabel(r"Observed - Upper Bound $|GIC|_{max}$")
        plt.ylabel("Density")
