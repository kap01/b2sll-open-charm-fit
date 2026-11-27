## point to the src files 
from pathlib import Path
import sys
PROJECT_ROOT = "/users/sd22284/b2sll_open_charm/repo/Rratio/kmatrix/src/"
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
plt.rcParams.update({'font.family' : 'serif',
                     'mathtext.fontset' : 'stix'})
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

from loading   import USER_PATH, load_fit_result, load_fit_conditions
from reporting import quietMode, loudMode, multipage_plot_layout

######## - set the inputs
## - where to read in the results from:
filestem = "/users/sd22284/b2sll_open_charm/running/2026_11_12/"
label = "DD_full/jitter_{i}/"
## - do you have any extra sets of points to plot?
# startvalues_filename = "/users/sd22284/b2sll_open_charm/running/2026_11_09/DD_psi_no_bkg/limits_high/fit_result.txt"
startvalues_filename = "/users/sd22284/b2sll_open_charm/running/2026_11_10/DD_psi/limits_high/fit_result.txt"

startvalues = load_fit_result(startvalues_filename)

## - options about plotting:
title =  None ##r"Fit results: no backgrounds, $\psi(2S)$ couples to $eff_{\psi}$ and $DD$ group" ##$D_{(s)}^{(*)}D_{(s)}^{(*)}$
outfilename_all = filestem + "summary_plots3/full_gs_results_witherrs.pdf"
outfilename_good = None# filestem + "summary_plots3/no_bkg_good_fit_results.pdf"
outfilename_starts = None# filestem + "summary_plots3/no_bkg_good_startvalues.pdf"

## - options about what to run/plot
print_status = None ## or list of the statuses

###### - helpers for the summary plots:
def setup_param_axes(names, title):
    """Rows of subplots for the masses (M_X), resonance couplings (g_X_k) and background
    terms (c_k_l), stacked vertically. The couplings are laid out as a grid with one row
    per resonance X and one column per channel k. Every parameter gets its own small
    subplot so its y axis can be scaled to its own values. Returns the figure, a dict of
    the axes (keyed by parameter name) and the x position of each parameter."""
    masses      = [n for n in names if n.startswith("M_")]
    couplings   = [n for n in names if n.startswith("g_")]
    backgrounds = [n for n in names if n.startswith("c_")]
    group_titles = {"M": r"masses $M_{X}$", "g": r"couplings $g_{X,k}$", "c": r"backgrounds $c_{k,l}$"}

    ## one row of the figure = (group, parameter names in that row, None where a coupling is not free)
    rows = []
    if len(masses) > 0:
        rows.append(("M", masses))
    if len(couplings) > 0:
        resonances, channels = [], []
        for n in couplings: ## g_X_k -> X, k (kept in the order they appear)
            X, k = n[2:].split("_", 1)
            if X not in resonances: resonances.append(X)
            if k not in channels:   channels.append(k)
        for X in resonances:
            rows.append(("g", [f"g_{X}_{k}" if f"g_{X}_{k}" in couplings else None for k in channels]))
    if len(backgrounds) > 0: ## e.g. no c_k_l in a no background fit
        rows.append(("c", backgrounds))

    n_max = max(len(r) for _, r in rows)
    fig = plt.figure(figsize=(1.9*n_max, 3.2*len(rows)))
    gs = fig.add_gridspec(len(rows), 2*n_max, hspace=0.8, wspace=1.6, top=1-0.5/len(rows)) ## half-width columns so shorter rows can be centred
    plt.suptitle(title, fontsize=17)

    axes, positions, group_axes = {}, {}, {}
    for i_r, (k, rowNames) in enumerate(rows):
        start = n_max - len(rowNames) ## centre the row
        for i_p, thisName in enumerate(rowNames):
            if thisName is None: ## coupling not in the fit, leave the cell empty
                continue
            thisAx = fig.add_subplot(gs[i_r, start+2*i_p : start+2*i_p+2])
            axes[thisName], positions[thisName] = thisAx, 0
            thisAx.set_xticks([0])
            thisAx.set_xticklabels([thisName], fontsize=12)
            thisAx.set_xlim(-0.5, 0.5)
            thisAx.tick_params(axis='y', labelsize=9)
            thisAx.yaxis.set_major_locator(MaxNLocator(nbins=3)) ## at most 4 y ticks
            group_axes.setdefault(k, []).append(thisAx)

    ## group title centred above the top row of each group
    for k, groupAxes in group_axes.items():
        x_lo = min(a.get_position().x0 for a in groupAxes)
        x_hi = max(a.get_position().x1 for a in groupAxes)
        y_top = max(a.get_position().y1 for a in groupAxes)
        fig.text((x_lo+x_hi)/2, y_top + 0.1/len(rows), group_titles[k], ha='center', va='bottom', fontsize=15)
    return fig, axes, positions

def add_zero_lines(axes):
    """Dashed line at zero for the couplings and backgrounds, only where zero is
    inside the range already chosen for that parameter (so it does not rescale the axis)."""
    for thisName, thisAx in axes.items():
        ylims = thisAx.get_ylim()
        if not thisName.startswith("M_") and ylims[0] < 0. < ylims[1]:
            thisAx.axhline(0., color='slategray', linewidth=0.75, linestyle='--', zorder=-10)
            thisAx.set_ylim(ylims)

def centred_offset(i_point, n_points, spacing=0.2):
    """x offset of point i_point of n_points so the set is centred on the tickmark,
    shrinking the spacing if needed so the points stay inside +/-0.4 of the tick."""
    spacing = min(spacing, 0.8/max(n_points, 1))
    return (i_point - (n_points-1)/2)*spacing

###### - read in results and start values:
results = []
result_jitters = [] ## jitter number of each entry in results, to match it to its start values
starts = []
start_jitters = []  ## jitter number of each entry in starts
# print(" Best fits:")
for i in range(1, 151):
    filename_r = filestem+label.format(i=i)+"fit_result.txt"
    filename_s = filestem+label.format(i=i)+"fit_conditions.txt"
    try:
        quietMode()
        results.append(load_fit_result(filename_r))
        result_jitters.append(i)
        loudMode()
    except FileNotFoundError:
        loudMode()
        print(f"\033[1;93m[FIT WARNING]\033[0m Fit {i} did not converge")
    try:
        quietMode()
        starts.append(load_fit_conditions(filename_s))
        start_jitters.append(i)
        loudMode()
    except FileNotFoundError:
        loudMode()
        print(f"\033[1;93m[FIT WARNING]\033[0m Fit {i} cannot find fit coniditions")
    
    if print_status != None:
        if results[-1]["fit_status"] in print_status:
            print(f"\033[1;93m[FITTER INFO]\033[0m Fit status {results[-1]['fit_status']} for Jitter {i}")
            print("              Jitter", i)

## extract informatino of the parameters and the good fits
names = [p for p in results[0]["values"].keys() if results[0]["errors"][p] is not None and "g_" in p]
best_fits = [i for i in range(len(results)) if results[i]["fit_status"] == 0]
best_fits_colours = ["mediumblue", "dodgerblue", "deepskyblue", "lightskyblue"]
best_fits_lines = ["dashed", "dotted", "-."]


if outfilename_all is not None:
    print(f"\033[1;93m[REPORT INFO]\033[0m Setting up to save all fits parameter dist to", outfilename_all)
    subplotLayout = multipage_plot_layout(len(names))
    outPDF = PdfPages(outfilename_all)

    loop_names, loop_pages = 0, 0
    while loop_names < len(names):
        spl = subplotLayout[loop_pages]
        fig, ax = plt.subplots(spl['nRows'], spl['nCols'],figsize=(spl['nCols']*3, spl['nRows']*3))
        if title is not None:
            plt.suptitle(title+f"; {len(results)} jitters", fontsize=17)
        ax = ax.flatten()
        for thisAx in ax:
            try:
                thisName = names[loop_names]
            except:
                thisAx.axis('off')
                continue
            # print(">>> ADD TO PLOT ",thisName)
            thisData = [r["values"][thisName] for r in results]
            thisAx.hist(thisData, bins='fd', histtype='stepfilled', color='darkmagenta', alpha=0.4, zorder=50)
            # thisAx.hist(thisData, histtype='step', color='darkmagenta', linewidth=2)
            ylims = thisAx.get_ylim()
            for i, (bf, cbf, lbf) in enumerate(zip(best_fits, best_fits_colours, best_fits_lines)):
                thisVal, thisErr = results[bf]["values"][thisName], results[bf]["errors"][thisName]
                if "witherrs" in outfilename_all:
                    halfY = ylims[1]/2
                    thisAx.errorbar([thisVal], halfY*(1+(i-1)*0.2), xerr=thisErr, color=cbf, elinewidth=1.9, capsize=3, markersize=3, marker='o')
                else:
                    thisAx.axvline(thisVal, color=cbf, lw=2., ls=lbf)
            if "witherrs" in outfilename_all:
                sv_ls = 'dashed'
            else:
                sv_ls = 'solid'
            thisAx.axvline(startvalues["values"][thisName], color="gold", lw=2., ls=sv_ls)
            thisAx.set_title(thisName, fontsize=15)
            loop_names +=1
        plt.tight_layout()
        fig.savefig(outPDF, format='pdf')
        loop_pages +=1
    outPDF.close()
 

if outfilename_starts is not None:
    print(f"\033[1;93m[REPORT INFO]\033[0m Setting up to save all just the start vals to", outfilename_starts)
    ## make equivalent of fig to above but with the start values not results, won't need uncerts
    fig, axes, positions = setup_param_axes(names, title+f"; start values of the {len(best_fits)} good fits")

    ## match the good fits to their start values by jitter number, as results and starts can differ in length
    starts_by_jitter = dict(zip(start_jitters, starts))
    good_starts = [starts_by_jitter.get(result_jitters[bf], {}).get("start_values", {}) for bf in best_fits]
    n_points = len(list(zip(best_fits, good_starts, best_fits_colours, best_fits_lines))) + 1 ## + 1 for the reference fit

    for i_names, thisName in enumerate(names):
        if thisName in axes:
            thisAx = axes[thisName]
        else:
            print(f"\033[1;93m[REPORT WARNING]\033[0m Parameter {thisName} is not a mass, coupling or background, omitting from plot")
            continue
        for i_bf, (bf, sbf, cbf, lbf) in enumerate(zip(best_fits, good_starts, best_fits_colours, best_fits_lines)):
            if thisName not in sbf:
                print(f"\033[1;93m[REPORT WARNING]\033[0m No start value for {thisName} in jitter {result_jitters[bf]}, omitting from plot")
                continue
            thisAx.plot(positions[thisName]+centred_offset(i_bf+1, n_points), sbf[thisName], color=cbf, markersize=6, marker='o', ls='none',
                        label=f"jitter {result_jitters[bf]}" if i_names == 0 else None)
        ## reference fit (startvalues) in gold, as in the full parameter plot
        thisAx.errorbar(positions[thisName]+centred_offset(0, n_points), startvalues["values"][thisName], yerr=startvalues["errors"][thisName], color="gold", elinewidth=1.9, capsize=3, markersize=4, marker='D',
                        label="reference fit" if i_names == 0 else None)

    add_zero_lines(axes)
    fig.legend(loc="center left", bbox_to_anchor=(0.91, 0.5), fontsize=11)
    fig.savefig(outfilename_starts, bbox_inches='tight')
    print(f"\033[1;93m[REPORT INFO]\033[0m plot saved to {outfilename_starts}")