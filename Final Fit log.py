#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 14:32:55 2026

@author: Dean Thomas
"""

#
# This script contains code used to perform regressions on the SWERVE data
# It includes preprocessing, linear regressions, creation of plots and tables
# for the paper.  The first thing that we do is define some procedures.
# The meat of the code is in if __name__ == "__main__":
#

import pandas as pd
import numpy as np
from os.path import join
from os import makedirs
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import pearsonr
import statsmodels.stats.diagnostic as dg
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from itertools import chain, combinations

COLORS = ['tab:blue',
         'tab:green',
         'tab:red',
         'tab:orange',
         'tab:brown',
         'tab:cyan',
         'tab:pink',
         'tab:olive',
         'tab:gray']

SYMBOLS = ['+',
           'o',
           's',
           'v',
           '^',
           '<',
           '>',
           'D',
           'x']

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
 
def result_plot(model, y_train, X_train, filename, key, color):
    """Create side-by-side plots of y fit vs y measured and residuals vs y fit
    
    Inputs:
        model = OLS model from statsmodels
        
        y_train = y training data
        
        X_train = x training data
        
        filename = name of file for storing plot
        
     Outputs:
        None beyond the plot
    """
        
    # Plot y_fit vs y_train 
    set_plot_rcParams()
    fig, ax = plt.subplots(1,2, figsize=(9.5,5))
    
    y_fit          = model.predict(X_train)
    y_train_values = y_train.values
    y_fit_values   = y_fit.values
    
    # Color code the sites
    for k, c in zip(key.unique(), color.unique()):
        idxs = np.where(key == k)
        ax[0].scatter(
            y_train_values[idxs],
            y_fit_values[idxs],
            label=k,
            s=20,
            color=COLORS[c],
            marker=SYMBOLS[c]
        )
    
    
    # Use the same x and y limits
    xmin, xmax = ax[0].get_xlim()
    ymin, ymax = ax[0].get_ylim()
    amin = min(xmin, ymin)
    amax = max(xmax, ymax)
    ax[0].set_xlim(amin, amax)
    ax[0].set_ylim(amin, amax)
    
    # Add 45 degree line
    ax[0].plot((amin,amax), (amin,amax))

    # Label axes
    ax[0].set_ylabel(y_train.name + ' Fit')
    ax[0].set_xlabel(y_train.name + ' Measured')
    ax[0].legend()
    
    # Plot residuals vs y_fit
    residuals_values = model.resid.values
    
    # Color code the sites
    for k, c in zip(key.unique(), color.unique()):
        idxs = np.where(key == k)
        # No legend will be generated if we don't pass label=species
        ax[1].scatter(
            y_fit_values[idxs],
            residuals_values[idxs],
            label=k,
            s=20,
            color=COLORS[c],
            marker=SYMBOLS[c]
        )

    ax[1].set_ylabel(r'Residuals')
    ax[1].set_xlabel(y_train.name)
    fig.tight_layout()
    
    fig.savefig(filename)
    return    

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
        
        aics = dict of AICc for best fit, key is number of variables in equation
        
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
        
def calculate_qr_aicc(model, n_obs):
    """ For a quantile regression, determine a pseudo AICc metric for best 
    subset elimination.  Per Cade & Noon (2003) we can use the pinball loss
    as a likelihood metric.
    
    Inputs:
        model = QuantReg model

        n_obs = number of observations in data
        
    Outputs:
          pseudo AICc
    """
    
    # number of parameters in model and the quantile being modeled
    k = len(model.params)
    q = model.q
    
    # The weighted sum of absolute differences is the objective function 
    # See discussion on pinball loss to understand why we multiple by q 
    # and q-1
    
    # We can calculate the pinball loss directly:
    residuals = model.model.endog - model.predict()
    pinball_loss = np.where(residuals >= 0, q * residuals, (q - 1) * residuals).sum()
    
    # pseudo AICc formula for Quantile Regression
    aicc = n_obs * np.log(pinball_loss / n_obs) + 2*k + 2*(k**2 + k)/(n_obs-k-1)
    
    return aicc

def best_subset_quantile(y_train, X_train, q=0.95):
    """Perform best subset elimination to find the best set of variables 
    for fit. In this process, we create every possible combination of 
    equations (see powerset below).  We identify the one-parameter equation
    with the highest pseudo R2, the two-parameter equation with the highest R2, etc.
    We then look to see which of these equations have the smallest pseudo AICc.
    
    This version is explicitly for quantile regression to find the 80% upper
    confidence bound, and it always includes the intercept. We expect the upper
    bound to be above the mean.
    
    Inputs:
        X = x training data

        y = y training data
        
        q = quantile for regression
        
      Outputs:
        bestr2 = dict of R2 for each OLS fit, key is number of variables in equation
            
        names = dict of names of variables in each OLS fit, key is number of 
            variables in equation
        
        aics = dict of pseudo AICc for best fit, key is number of variables in equation
        
        models = dict of OLS fits for best fit, key is number of variables in equation
        
        X_data = dict of X training data used for best fits, includes only variables used
            in the final fit, key is number of variables in equation
            
    """
    # All possible combinations of variables
    def powerset(iterable):
        s = list(iterable)
        return chain.from_iterable(combinations(s, r) for r in range(1, len(s)+1))

    # Check loss aka pinball loss
    def check_loss(u, tau):
        	return np.sum(u * (tau - (u < 0)))

    # Pseudo R2, tested by comparing the pseudo R2 reported in fit summary
    # Surprisingly, there doesn't seem to be a way to extract pseudo-R2 from quantreg
    def pseudo_R2( result ):
        y = result.model.endog
        yhat = result.predict()
        tau = result.q
        S_model = check_loss(y - yhat, tau)
        y0 = np.repeat(np.quantile(y, tau), len(y))
        S_null = check_loss(y - y0, tau)
        r2_pseudo = 1 - S_model / S_null
        return r2_pseudo

    # Ignore the intercept (1 in range rather than 0)
    combos = powerset( list(range(1,X_train.shape[1]))  )
    
    # Setup storage for the results 
    # Best fit is fit with highest R2
    bestr2  ={} # best R2
    names   ={} # variables in best fit
    aics    ={} # AIC for best fit
    models  ={} # model for best fit
    X_data  ={} # independent data for best fit
    
    # Loop thru all possible combinations
    for combo in combos:
        # Add the intercept back in.
        combo = (0,) + combo
        # Extract out the independent variables for this fit
        X_small = X_train.iloc[:,list(combo)]
    
        # Fit equation
        fit = sm.QuantReg(y_train, X_small).fit(q=q, max_iter=10000)  
    
        # Collect metrics if this fit has the best R2 for type of equation
        # e.g., look at len(combo) to determine if the equation has 1 variable, 
        # 2 variables, etc.
        r2 = pseudo_R2( fit )
        l  = len(combo)
    
        # If this is the best fit for this length of equation, store the data
        if l in bestr2:
            if r2 > bestr2[l]:
                bestr2[l] = r2
                aics[l]   = calculate_qr_aicc(fit, len(X_small))
                names[l]  = X_small.columns
                models[l] = fit
                X_data[l] = X_small
        else:
            bestr2[l] = r2
            aics[l]   = calculate_qr_aicc(fit, len(X_small))
            names[l]  = X_small.columns
            models[l] = fit
            X_data[l] = X_small

    return bestr2, names, aics, models, X_data

def breuschpagan_test(model):
    """Perform Breusch-Pagan Lagrange Multiplier test for heteroscedasticity.
    Tests the hypothesis that the residual variance does not depend on the 
    variables in x

    Inputs:
        model = statsmodel OLS model

     Outputs:
        None other than print statements
    """    
    # Get the results of the Breusch-Pagan test
    bp_test = dg.het_breuschpagan(model.resid, model.model.exog)
    
    # Get the test results, and print them out
    labels = ['Lagrange Multiplier statistic', 'p-value', 'f-value', 'f p-value']
    bp_results = dict(zip(labels, bp_test))

    print("Breusch-Pagan Test Results:")
    for key, value in bp_results.items():
        print(f"{key}: {value:.4e}")
    
    if bp_results['p-value'] < 0.05:
        print("\nResult: Heteroscedasticity detected")
    else:
        print("\nResult: No significant heteroscedasticity")
        
    return

if __name__ == "__main__":
    
    #########################################################################
    #
    # Main body of code. Start by reading the data
    #
    #########################################################################
    
    # Read Lucy's SWERVE data
    df = pd.read_pickle('./data/regression_data_gic_max.pkl')

    # Prep the data.
    
    # Pull out the color info.  Used to select from COLORS for plots.
    color = df['color']
    
    # Pull the key info, we use it to color code the storms
    key = df['key']
    
    # Pull the site_id info, we use below for table in the paper
    site_id = df['site_id']
    
    # Drop color, site_id and key, they are not used in the fits
    df = df.drop(['color', 'site_id', 'key'], axis=1)
    
    # Select dependent and independent variables. 
    dependent = 'gic_max'
    y_train = df[dependent]
    X_train = df.drop([dependent], axis=1)
    
    # Create directory for plots
    makedirs('./plots/', exist_ok=True)

    #########################################################################
    # 
    # Check the data for collinearity
    #
    #########################################################################

    # Create the scatter matrix and correlation matrix below, we examine the 
    # independent variables used in the OLS fit.  
    names = X_train.columns
    
    set_plot_rcParams()
    axes = pd.plotting.scatter_matrix(X_train[names])
    for i in range(np.shape(axes)[0]):
        for j in range(np.shape(axes)[1]):
            if i < j:
                axes[i,j].set_visible(False)   
    
    plt.savefig( join( 'plots', 'scatter_matrix.png') )
    
    print( 'Correlation matrix for OLS data')
    print()
    print( X_train[names].corr() )

    # By looking at scatter matrix and correlation matrix, we know the data does 
    # not have collinearity problems
        
    #########################################################################
    #
    # Give the columns pretty names for the paper, and standardize the data
    #
    #########################################################################

    # Rename columns so we have prettier names in LaTex
    y_train.columns = [r'$|\text{GIC}|_{\text{max}}$']
    X_train.columns = [r'$(B_z^{IMF})_{\text{min}}$', r'$(V_x)_{\text{max}}$', 
                       r'$\alpha$', r'$\beta$']
    
    # We want to standardize the variables because they have different orders of 
    # magnitude and units
    y_train_std = pd.DataFrame( y_train )
    y_train_std.columns = [r'$|\text{GIC}|_{\text{max}}$']
    X_train_std = deepcopy(X_train)
    
    scalery_org = StandardScaler()
    scalery_org.fit(y_train_std)
    scaled = scalery_org.transform(y_train_std)
    y_train_std = pd.DataFrame(scaled, columns=y_train_std.columns)
    y_train_std = y_train_std[r'$|\text{GIC}|_{\text{max}}$']
    
    scalerX_org = StandardScaler()
    scalerX_org.fit(X_train_std)
    scaled = scalerX_org.transform(X_train_std)
    X_train_std = pd.DataFrame(scaled, columns=X_train_std.columns)
    X_train_std = sm.add_constant(X_train)
    
    #########################################################################
    #
    # Do the intial fit
    #
    #########################################################################

    # No problems with the data, so we create an OLS regression model
    initial_model = sm.OLS(y_train_std, X_train_std).fit()
    print()
    print(initial_model.summary())
    
    result_plot(initial_model, y_train_std, X_train_std, join( 'plots', 'initialfit.png' ), 
                key, color)

    #########################################################################
    #
    # Measure Heteroscedasticity
    #
    #########################################################################

    print()
    print( 'Heteroscedasticity in initial model...')
    breuschpagan_test(initial_model)
    
    #########################################################################
    #
    # Fix Heteroscedasticity
    #
    #########################################################################

    y_train_log = np.log10(y_train)
    
    # We want to standardize the variables because they have different orders of 
    # magnitude
    y_train_log_std = pd.DataFrame( y_train_log )
    y_train_log_std.columns = [r'$\log_{10}(|\text{GIC}|_{\text{max}})$']
    
    scalery_log = StandardScaler()
    scalery_log.fit(y_train_log_std)
    scaled_log = scalery_log.transform(y_train_log_std)
    y_train_log_std = pd.DataFrame(scaled_log, columns=y_train_log_std.columns)
    y_train_log_std = y_train_log_std[r'$\log_{10}(|\text{GIC}|_{\text{max}})$']
    
    #########################################################################
    #
    # Do the fit on log transformed data
    #
    #########################################################################

    log_model = sm.OLS(y_train_log_std, X_train_std).fit()
    print()
    print(log_model.summary())
    
    result_plot(log_model, y_train_log_std, X_train_std, join( 'plots', 'logfit.png' ), 
                key, color)

    #########################################################################
    #
    # Measure Heteroscedasticity
    #
    #########################################################################

    print()
    print( 'Heteroscedasticity in log model...')
    breuschpagan_test(log_model)
    
    # Heteroscedasticity is resolved.
    
    #########################################################################
    #
    # Address parabolic shape in the residuals, indicating higher-order
    # terms are needed
    #
    #########################################################################
    
    # In the above plot, residual variance looks better, but we see a curvature 
    # in the residuals that implies a non-linearity. So we will add higher-order 
    # terms.
    
    X_train[r'$\alpha^2$'] = X_train[r'$\alpha$'] * X_train[r'$\alpha$'] 
    X_train[r'$\beta^2$'] = X_train[r'$\beta$'] * X_train[r'$\beta$'] 
    X_train[r'$(B_Z^{IMF})_{\text{min}}^2$'] = X_train[r'$(B_z^{IMF})_{\text{min}}$'] * X_train[r'$(B_z^{IMF})_{\text{min}}$'] 
    X_train[r'$(V_X)_{\text{max}}^2$'] = X_train[r'$(V_x)_{\text{max}}$'] * X_train[r'$(V_x)_{\text{max}}$'] 
    
    X_train[r'$(B_Z^{IMF})_{\text{min}} \cdot (V_X)_{\text{max}}$'] = X_train[r'$(B_z^{IMF})_{\text{min}}$'] * X_train[r'$(V_x)_{\text{max}}$'] 
    X_train[r'$\alpha \cdot (B_Z^{IMF})_{\text{min}}$'] = X_train[r'$(B_z^{IMF})_{\text{min}}$'] * X_train[r'$\alpha$'] 
    X_train[r'$\beta \cdot (B_Z^{IMF})_{\text{min}}$'] = X_train[r'$(B_z^{IMF})_{\text{min}}$'] * X_train[r'$\beta$'] 
    
    X_train[r'$\alpha \cdot (V_X)_{\text{max}}$'] = X_train[r'$(V_x)_{\text{max}}$'] * X_train[r'$\alpha$'] 
    X_train[r'$\beta \cdot (V_X)_{\text{max}}$'] = X_train[r'$(V_x)_{\text{max}}$'] * X_train[r'$\beta$'] 
    
    X_train[r'$\alpha \cdot \beta$'] = X_train[r'$\alpha$'] * X_train[r'$\beta$'] 
    
    # Create a new model using log10(|GIC|max) and higher-order terms
    # We want to standardize the variables because they have different orders 
    # of magnitude, and we have interaction terms    
    scalerX_hiorder = StandardScaler()
    scalerX_hiorder.fit(X_train)
    scaled = scalerX_hiorder.transform(X_train)
    X_train_hiorder_std = pd.DataFrame(scaled, columns=X_train.columns)
    X_train_hiorder_std = sm.add_constant(X_train_hiorder_std)
    
    #########################################################################
    #
    # Do best subset elimination for the paper to avoid overfitting
    #
    #########################################################################

    # Prepare to do a AICc best subset regression to find the best set of 
    # variables to include.  In this process, we create all possible combinations
    # of the X variables.  All 1 parameter equantions, all 2 parameter equations,
    # ... up to the equation that contains all parameters.  
    # We'll identify the equations with the highest R2 and lowest AICc.
      
    print()
    print( 'Results from best subset elimination...')
    print()
    bestr2, names, aics, aicmodels, X_aicmodels = best_subset_aic(y_train_log_std, 
                                                                deepcopy(X_train_hiorder_std))

    # Plot AIC fit metrics
    fig, ax = plt.subplots(1,2, figsize=(9,4.5))
    
    ax[0].scatter( bestr2.keys(), aics.values(), s=5)
    ax[0].set_xticks( (2,4,6,8,10,12,14,16) )
    ax[0].set_ylabel(r'AICc')
    ax[0].set_xlabel(r'Number of Parameters')
    
    ax[1].scatter( bestr2.keys(), bestr2.values(), s=5)
    ax[1].set_xticks( (2,4,6,8,10,12,14,16) )
    ax[1].set_ylim([0,1])
    ax[1].set_ylabel(r'$\text{R}^2$')
    ax[1].set_xlabel(r'Number of Parameters')
    
    fig.savefig( join( 'plots', 'aicmetrics.png') )

    AIC_MODEL = 6 # Based on AICc, this is the best model

    result_plot(aicmodels[AIC_MODEL], y_train_log_std, X_aicmodels[AIC_MODEL], 
                join( 'plots', 'aicfit.png' ), key, color)
    
    print()
    print(aicmodels[AIC_MODEL].summary())

    # Pearson correlation coefficient
    y_aicmodel = aicmodels[AIC_MODEL].predict(X_aicmodels[AIC_MODEL])
    r = pearsonr(y_train_log_std, y_aicmodel)
    print()
    print('r: %.2f' % r[0])
    print('r p-value: %e' % r[1] )

    # print out the equation in LaTex to include in report
    print()
    print( 'AIC best subset equation, {AIC_MODEL} variables:')
    print()
    coeff = aicmodels[AIC_MODEL].params
    s=r'\log_{10}(|GIC|_{\text{max}}) = '
    for k in coeff.keys():
        s = s + r' + %.3f' % coeff[k] + k[1:-1]
    print(s)
          
    #########################################################################
    #
    # Validate that one storm is not driving the results.
    #
    #########################################################################

    # r2_delta: This tells you how much a storm "explains" the model. We see how
    # much variance is explained by a given storm. A big change in R2 indicates 
    # that the storm is determining a large fraction of the variance in the data.
    # Or if it is a large negative number, its making the fit worse.
    
    # sum_cooks: This measures "influence," the impact each data point has on 
    # the overall regression model. A Cook's distance > 1 indicates the point
    # is influential.  The sum of Cook's distances for all points in a storm
    # describes how influential the storm is.
    
    print()
    print( 'Drop storms one at a time to check change in R2 and Cooks Distance')
    print()

    x_org = deepcopy(X_aicmodels[AIC_MODEL])
    x_org['key'] = key
    x_org[r'$\log_{10}(|GIC|_{\text{max}})$'] = y_train_log_std    
    
    baseline_r2 = aicmodels[AIC_MODEL].rsquared  
    loso_list = [] # leave one storm out list
    
    # Iterate over the nine storms which have different dates
    for i, k in enumerate( np.array(['2024-05-10', '2024-12-31', '2024-10-10', 
            '2013-10-02','2023-03-23', '2024-03-23', '2021-11-03', '2024-08-11',
            '2025-04-15'], dtype=object) ):

        X_train = deepcopy(x_org)
        X_train = X_train.drop(X_train[X_train['key'] == k].index)
        X_train = X_train.drop('key', axis=1)
        y_train = X_train[r'$\log_{10}(|GIC|_{\text{max}})$']
        X_train = X_train.drop(r'$\log_{10}(|GIC|_{\text{max}})$', axis=1)
        
        temp_model = sm.OLS(y_train, X_train).fit() 
        
        loso_list.append({
            'key': k,
            'r2_without': temp_model.rsquared,
            'r2_delta': baseline_r2 - temp_model.rsquared,
            'obs_count': len(x_org) - len(X_train)
        })
    
    loso_df = pd.DataFrame(loso_list)
    
    # Storm Influence (Cook's Distance)
    influence = aicmodels[AIC_MODEL].get_influence()
    cooks_d = influence.cooks_distance[0]
    influence_df = pd.DataFrame({'key': key, 'cooks_d': cooks_d})
    storm_leverage = influence_df.groupby('key')['cooks_d'].sum().rename('sum_cooks')
    
    # Summary Table
    summary = pd.merge(loso_df, storm_leverage, on='key')
    summary = summary.sort_values(by='r2_delta', ascending=False).reset_index()
    
    print("Influential Storms Summary")
    print(summary[['key', 'r2_without', 'r2_delta', 'sum_cooks', 'obs_count']])    
    print()
    
    print('Latex influential storms summary for the paper')
    
    print()
    print( r'\begin{tabular}{ c | c | c |c | c }' )
    print( r'Date & $R^2$ without & $\Delta R^2$ &  $\Sigma D_i$ & Num. Obs.\\' )
    print( r'\hline')
    for i in range(len(summary)):
        print( str(summary['key'][i]) + '& %.3f & %.3f & %.3f & %i \\\\' % 
              (summary['r2_without'][i], summary['r2_delta'][i], 
               summary['sum_cooks'][i], summary['obs_count'][i]) )
    print('\end{tabular}')
    print()
 
    #########################################################################
    #
    # For the paper, print out a table of standardize parameters
    #
    #########################################################################
    
    print()
    print('Parameters to standardize data:')
    print()
    
    print( r'\begin{tabular}{ c | c | c  }' )
    print( r'Parameter & Mean & Std. Dev.  \\' )
    print( r' & $(\mu)$ & $(\sigma)$  \\' )
    print( r'\hline')
    # Get the values for the GIC_max scaling, the untransformed y data
    scaley = scalery_org.scale_
    meany = scalery_org.mean_
    featuresy = scalery_org.feature_names_in_
    for i, feature in enumerate(featuresy):
        print( feature + ' & %.3f' % meany[i] + ' & %.3f' % scaley[i] + '\\\\')
    
    # Now the new scales for the transformed y data
    scaley = scalery_log.scale_
    meany = scalery_log.mean_
    featuresy = scalery_log.feature_names_in_
    for i, feature in enumerate(featuresy):
        print( feature + ' & %.3f' % meany[i] + ' & %.3f' % scaley[i] + '\\\\')
    
    # Scales for X data
    scalex = scalerX_hiorder.scale_
    meanx = scalerX_hiorder.mean_
    featuresx = scalerX_hiorder.feature_names_in_
    for i, feature in enumerate(featuresx):
        print( feature + ' & %.3f' % meanx[i] + ' & %.3f' % scalex[i] + '\\\\')
    print('\end{tabular}')
    print()

    #########################################################################
    #
    # Convert the equations to LaTeX to include in paper
    #
    #########################################################################
    
    # Print out the equations in LaTex to include in report.  We include all
    # the equations in the AICc valley
    for i in (5,6,7,8):
        print()
        print( 'AIC best subset equation, %i variables:' % i )
        print()
        print('\\begin{equation}')
        print('\\begin{split}')
        coeff = aicmodels[i].params
        s=r'\log_{10}(|GIC|_{\text{max}}) = '
        for k in coeff.keys():
            s = s + r' + %.3f' % coeff[k] + k[1:-1]
        print(s)
        print('\\end{split}')
        print('\\end{equation}')

    # Convert the (5,6,7,8)-parameter equations to non-standardized variables
    for i in (5,6,7,8):
        print()
        print( 'Non-standardized equation, %i variables:' % i)
        print()
        B = {}
        B0 = meany[0]
        coeff = aicmodels[i].params
        for k in coeff.keys():
            idx = np.where( featuresx == k )
            B[k] = coeff[k] * scaley[0] / scalex[idx]
            B0 = B0 - B[k][0] * meanx[idx][0]
        
        print('\\begin{equation}')
        print('\\begin{split}')
        s=r'\log_{10}(|GIC|_{\text{max}}) = %.3e' % B0
        for k in B.keys():
            s = s + r' + %.3e' % B[k][0] + k[1:-1]
        print(s)
        print('\\end{split}')
        print('\\end{equation}')

    #########################################################################
    #
    # Use quantile regression to find 80% upper bound
    #
    #########################################################################
    
    if True:
        # Quantile for regression
        QUANTILE80 = 0.8
        
        print()
        print( 'Results from quantile best subset elimination...')
        print()
        bestr2_q80, names_q80, aics_q80, aicmodels_q80, X_aicmodels_q80 = best_subset_quantile(y_train_log_std, 
                                                                    deepcopy(X_train_hiorder_std), q=QUANTILE80)
                
        # Plot quantile fit metrics
        fig, ax = plt.subplots(1,2, figsize=(9,4.5))
        
        ax[0].scatter( bestr2_q80.keys(), aics_q80.values(), s=5)
        ax[0].set_xticks( (2,4,6,8,10,12,14,16) )
        ax[0].set_ylabel(r'Pseudo AICc')
        ax[0].set_xlabel(r'Number of Parameters')
        
        ax[1].scatter( bestr2_q80.keys(), bestr2_q80.values(), s=5)
        ax[1].set_xticks( (2,4,6,8,10,12,14,16) )
        ax[1].set_ylim([0,1])
        ax[1].set_ylabel(r'Pseudo $\text{R}^2$')
        ax[1].set_xlabel(r'Number of Parameters')
        
        fig.savefig( join( 'plots', 'quantmetrics.png') )
    
        # This is the model we select based on pseudo AICc 
        QUANTILE_MODEL80 = 7
    
        result_plot(aicmodels_q80[QUANTILE_MODEL80], y_train_log_std, X_aicmodels_q80[QUANTILE_MODEL80], 
                    join( 'plots', 'quantilefit.png' ), key, color)
        
        print()
        print(aicmodels_q80[QUANTILE_MODEL80].summary())
    
        # Print out the equation in LaTex to include in report
        print()
        print( f'Quantile (80) best subset equation, {QUANTILE_MODEL80} variables:')
        print()
        coeff = aicmodels_q80[QUANTILE_MODEL80].params
        s=r'\log_{10}(|GIC|_{max(80)}) = '
        for k in coeff.keys():
            s = s + r' + %.3f' % coeff[k] + k[1:-1]
        print(s)
            
        # Convert the QUANTILE_MODEL-parameter equation to non-standardized variables
        print()
        print( 'Non-standardized equation:')
        print()
        B = {}
        B0 = meany[0]
        coeff = aicmodels_q80[QUANTILE_MODEL80].params
        for k in coeff.keys():
            # Handle special case of constant in eqn
            if k == 'const':
                B0 = B0 + coeff[k] * scaley[0]
            else:
                idx = np.where( featuresx == k )
                B[k] = coeff[k] * scaley[0] / scalex[idx]
                B0 = B0 - B[k][0] * meanx[idx][0]
        
        print('\\begin{equation}')
        print('\\begin{split}')
        s=r'\log_{10}(|GIC|_{max(80)}) = %.3e' % B0
        for k in B.keys():
            if k != 'const':
                s = s + r' + %.3e' % B[k][0] + k[1:-1]
        print(s)
        print('\\end{split}')
        print('\\end{equation}')

    #########################################################################
    #
    # Use quantile regression to find 95% upper bound
    # Note, it provides excessively large estimates for GICmax
    #
    #########################################################################
    
    if True:
        # Quantile for regression
        QUANTILE95 = 0.95
        
        print()
        print( 'Results from quantile best subset elimination...')
        print()
        bestr2_q95, names_q95, aics_q95, aicmodels_q95, X_aicmodels_q95 = best_subset_quantile(y_train_log_std, 
                                                                    deepcopy(X_train_hiorder_std), q=QUANTILE95)
                
        # Plot quantile fit metrics
        fig, ax = plt.subplots(1,2, figsize=(9,4.5))
        
        ax[0].scatter( bestr2_q95.keys(), aics_q95.values(), s=5)
        ax[0].set_xticks( (2,4,6,8,10,12,14,16) )
        ax[0].set_ylabel(r'Pseudo AICc')
        ax[0].set_xlabel(r'Number of Parameters')
        
        ax[1].scatter( bestr2_q95.keys(), bestr2_q95.values(), s=5)
        ax[1].set_xticks( (2,4,6,8,10,12,14,16) )
        ax[1].set_ylim([0,1])
        ax[1].set_ylabel(r'Pseudo $\text{R}^2$')
        ax[1].set_xlabel(r'Number of Parameters')
        
        fig.savefig( join( 'plots', 'quantmetrics95.png') )
    
        # This is the model we select based on pseudo AICc 
        QUANTILE_MODEL95 = 11
    
        result_plot(aicmodels_q95[QUANTILE_MODEL95], y_train_log_std, X_aicmodels_q95[QUANTILE_MODEL95], 
                    join( 'plots', 'quantilefit95.png' ), key, color)
        
        print()
        print(aicmodels_q95[QUANTILE_MODEL95].summary())
    
        # Print out the equation in LaTex to include in report
        print()
        print( f'Quantile (95) best subset equation, {QUANTILE_MODEL95} variables:')
        print()
        coeff = aicmodels_q95[QUANTILE_MODEL95].params
        s=r'\log_{10}(|GIC|_{max(95)}) = '
        for k in coeff.keys():
            s = s + r' + %.3f' % coeff[k] + k[1:-1]
        print(s)
            
        # Convert the QUANTILE_MODEL-parameter equation to non-standardized variables
        print()
        print( 'Non-standardized equation:')
        print()
        B = {}
        B0 = meany[0]
        coeff = aicmodels_q95[QUANTILE_MODEL95].params
        for k in coeff.keys():
            # Handle special case of constant in eqn
            if k == 'const':
                B0 = B0 + coeff[k] * scaley[0]
            else:
                idx = np.where( featuresx == k )
                B[k] = coeff[k] * scaley[0] / scalex[idx]
                B0 = B0 - B[k][0] * meanx[idx][0]
        
        print('\\begin{equation}')
        print('\\begin{split}')
        s=r'\log_{10}(|GIC|_{max(95)}) = %.3e' % B0
        for k in B.keys():
            if k != 'const':
                s = s + r' + %.3e' % B[k][0] + k[1:-1]
        print(s)
        print('\\end{split}')
        print('\\end{equation}')
    
    #########################################################################
    #
    # Create table of the raw data to put into the paper
    #
    #########################################################################

    if False:
        df.columns = [r'$|GIC|_{\text{max}}$', r'$(B_z^{IMF})_{\text{min}}$', 
                      r'$(V_x)_{\text{max}}$', r'$\alpha$', r'$\beta$']
        
        df['Site ID'] = site_id
        df['Date'] = key
    
        print()
        print(df.to_latex(float_format="%.4f", index=False)) 
        # print()
        

