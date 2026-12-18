import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

## suppress warnings about the complex numbers as we have to drop the complex
## property to plot them
import warnings
warnings.filterwarnings('ignore', category=np.exceptions.ComplexWarning)

from chew_mandelstams import s_threshold
from physics import R_model_separated, sigma_model_separated, precompute_kinematics
from loading import load_data, USER_PATH, DEFAULT_FIT_RANGE

mytrapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

mpl_presets = { 'font.family': 'serif',
                'mathtext.fontset': 'stix',
                'axes.labelsize': 16,
                'xtick.labelsize': 12, 'ytick.labelsize': 12,
                'legend.fontsize': 13, 'axes.titlesize': 18,
              }

plt.rcParams.update(mpl_presets)

colourList = ["mediumvioletred", "#FF3EB7", "orchid", "whitesmoke", "#8AD291", "limegreen", "#36742D"]
my_cmap = LinearSegmentedColormap.from_list('my_cmap', colourList)


###### ------- FITTING ------- #######
dict_fit_status = {
    0 : "Fit is valid with positive definite + accurate covariance",
    1 : "Fit is valid but covariance forced to be positive definite",
    2 : "Fit is valid but covariance not postive definite",
    3 : "Fit is valid but Hesse() failed",
    4 : "No valid minima found",
    None: "***ERROR IN FIT VALIDATION***" ## should be unreachable
}

def limit_warning(m, param_spec):
    """Warn if any of the fit parameters have hit their limits when
    the fit is reported as minimised. Use result being less than 0.1% 
    of itself to the limit value as equality"""
    for name, lims in zip(param_spec.names, param_spec.limits):
        ## catch cases of fixed parameters don't need this check
        if m.fixed[name]:
            continue
        result = m.values[name]
        # print(f"[TEMP READOUT CHECK] {name} {result} {lims[0]} {lims[1]}")
        if np.isclose(result, lims[0]):
        # if abs(result-lims[0]) < abs(0.0001*result):
            print(f"\033[1;92m[REPORT INFO]\033[0m ***WARNING***")
            print(f"              parameter {name} has converged at lower limit {result}")
        elif np.isclose(result, lims[1]):
        # elif abs(result-lims[1]) < abs(0.0001*result):
            print(f"\033[1;92m[REPORT INFO]\033[0m ***WARNING***")
            print(f"              parameter {name} has converged at upper limit {result}")
    return

def save_conditions(param_spec, setup, limits, n_points, out_txt=None):
    """Write a record of what a fit was actually run with: starting values
    and limits for every free parameter, and the channel / coupling-group
    setup. Meant to be called alongside report() so a fit's *inputs* are
    saved next to its *outputs*, and a past fit can be reproduced or
    audited later without re-reading the config it came from."""
    lines = ["=" * 66, " FIT CONDITIONS", "=" * 66, ""]

    lines.append("-- overview --")
    lines.append(f"   Number of channels        : {len(setup.names)}")
    lines.append(f"   Number of resonances      : {len(param_spec.res_mass_idx)}")
    lines.append(f"   Number of coupling groups : {len(set(setup.groups))}")
    lines.append(f"   z0 value (q0 value)       : {setup.z0} ({1/setup.z0:.4f})")
    lines.append("")

    lines.append("-- data fitted --")

    # if "inclusive" in limits:
    for mode, n in n_points.items():
        if mode == "total":
            continue
        rng = limits["inclusive"] if mode == "inclusive" else limits["exclusive"][mode]
        lines.append(f"   {mode:{' '}<10}    : {rng['low']:{' '}<5} - {rng['high']:{' '}<5}  |  {n:{' '}<7} datapoints")

    lines.append("")

    # if inc_data is not None:
    #     lines.append(f"   {'inclusive':{' '}<10}    : {limits['inclusive']['low']:{' '}<5} - {limits['inclusive']['high']:{' '}<5}  |  {len(inc_data[0]):{' '}<7} datapoints")
    #                 #  f"{limits.get('inclusive', DEFAULT_FIT_RANGE).get('low', DEFAULT_FIT_RANGE['low'])} - "
    #                 #  f"{limits.get('inclusive', DEFAULT_FIT_RANGE).get('high', DEFAULT_FIT_RANGE['high'])}   | "
    #                 #  f"{len(inc_data[0])} events")
    # if exc_data is not None:
    #     for i_ex, data in exc_data.items():
    #         # rng = limits.get("exclusive", {}).get(name, DEFAULT_FIT_RANGE)
    #         lines.append(f"   {setup.exclusive_names[i_ex]:{' '}<10}    : {limits['exclusive'][setup.exclusive_names[i_ex]]['low']:{' '}<5} - {limits['exclusive'][setup.exclusive_names[i_ex]]['high']:{' '}<5}  |  {len(data[0]):{' '}<7} datapoints")
    # lines.append("")

    lines.append("-- channels --")
    for i_c, name in enumerate(setup.names):
        if i_c == setup.production_idx:
            role = "production"
        elif i_c in setup.channel_idxs:
            role = "open-charm"
        else:
            role = "closed"
        line = f"   [{i_c:{' '}<3}]{name:12s} mass={setup.masses[i_c]:.6f}  L={setup.oam[i_c]}  group={setup.groups[i_c]:8s} ({role})"
        if setup.exclusive_idxs[i_c] is not None:
            line+=f"  exc-mode={setup.exclusive_names[setup.exclusive_idxs[i_c]]}"
        lines.append(line)
    lines.append("")
 
    groups = []
    for group in setup.groups:
        if group not in groups:
            groups.append(group)
    lines.append("-- coupling groups (unique) --")
    lines.append("   " + ", ".join(groups))
    lines.append("")
 
    lines.append("-- starting values & limits --")
    for name, start, lims in zip(param_spec.names, param_spec.start, param_spec.limits):
        if type(lims) == str:
            lines.append(f"   {name:14s} start={start:+9.4f}   ------{lims}------")
        else:
            lines.append(f"   {name:14s} start={start:+9.4f}   limits=({lims[0]:+7.3f}, {lims[1]:+7.3f})")
    lines.append("=" * 66)
 
    text = "\n".join(lines)
    if out_txt is not None:
        with open(out_txt, 'w') as outfile:
            outfile.write(text + "\n")
        print(f"\033[1;92m[REPORT INFO]\033[0m conditions saved to {out_txt}")
        return None
    else:
        print(text)

def report(m, fit_status, n_points, cost_breakdown, param_spec, out_txt=None):
    # len_x = len(inc_data[0]) if inc_data is not None else 0
    # for name, data in (exc_data.items() or {}):
    #     len_x += len(data[0]) or 0
    # len_x = n_points["total"]

    ndf = n_points["total"] - m.nfit
    lines = [
        "=" * 66,
        f" Fit status   : {fit_status}    - {dict_fit_status[fit_status]}",
        f" chi2         : {m.fval:.2f}",
        f" ndf          : {ndf}   (N = {n_points['total']}, free params = {m.nfit})",
        f" chi2 / ndf   : {m.fval/ndf:.3f}",
        "-" * 66,
    ]

    for mode in n_points.keys():
        if mode == "total":
            continue
        lines.append(f" {mode:<10} : chi2 = {cost_breakdown[mode]:>10.2f} / {n_points[mode]:>5} points = {cost_breakdown[mode]/n_points[mode]:>8.3f}")
    lines.append(f" {'penalty':<10} : chi2 = {cost_breakdown['penalty']}")
    lines.append("-"*66)

    for name in param_spec.names:
        if m.fixed[name]: ## don't report a meaningless error on a fixed parameter
            lines.append(f"   {name:14s} = {m.values[name]:+9.4f}      ------")
        else:
            lines.append(f"   {name:14s} = {m.values[name]:+9.4f}  +/- {m.errors[name]:.4f}")
    lines.append("=" * 66)

    text = "\n".join(lines)
    print(text)
    if out_txt is not None:
        with open(out_txt, 'w') as outfile:
            outfile.write(text + "\n")
        print(f"\033[1;92m[REPORT INFO]\033[0m fit result saved to {out_txt}")


def make_plot(m, param_spec, setup, config, mode, exc_idx=None, n_points={}, cost_breakdown={}, out_pdf=None, data_only=False):
    ## function for extracting the mode / channel
    def _select_mode(block):  ## pick this mode's (and channel's) entry from a split config block
        return block.get(mode, {}) if mode == "inclusive" else block.get(mode, {}).get(name, {})

    ## extract a minimal config for the mode / channel:
    name = setup.exclusive_names[exc_idx] if exc_idx is not None else None
    plot_cfg = {}
    for key, value in config["plotting"].items():
        if isinstance(value, dict) and mode in value:   ## split by mode, e.g. limits, source_tex and see if in/exclusive is a key
            plot_cfg[key] = _select_mode(value)
        else:                                            ## not split, e.g. group_tex
            plot_cfg[key] = value
    ## and additionallu the fit range, just put in the plot_cfg too
    plot_cfg["fit_range"] = _select_mode(config["fit"]["fit_range"])

    ## set up a lambda for calling the correct model:
    par = np.array([m.values[name] for name in param_spec.names])
    bare_masses, g, c, baseline = param_spec.unpack(par)
    if mode == "inclusive":
        model = lambda kin: R_model_separated(bare_masses, g, c, baseline, kin, setup)
    else:
        model = lambda kin: sigma_model_separated(setup.exc_ownidx[exc_idx], bare_masses, g, c, kin, setup)

    ## fit limits variables for ease
    plot_lo = plot_cfg["limits"].get("low", None) ##  if plot_cfg["limits"] is not None else None
    plot_hi = plot_cfg["limits"].get("high", None) ## if plot_cfg["limits"] is not None else None

    ## - prepare data
    ## find the path
    data_paths = _select_mode(config["paths"]["data_path"])
    ## load the data
    x_all, y_all, eyl_all, eyh_all, ids = load_data([USER_PATH+p for p in data_paths], plot_cfg['limits'], return_id=True) ##data
    ## sort in terms of sqrt s value
    sorted_idx = np.argsort(x_all)
    ## shuffle all the data to be in sorted order
    x_all, y_all, eyl_all, eyh_all, ids = x_all[sorted_idx], y_all[sorted_idx], eyl_all[sorted_idx], eyh_all[sorted_idx], ids[sorted_idx]
    ## find the idx of lowest and highest elements to include
    lo_idx = np.searchsorted(x_all, plot_lo, side='left') if plot_lo is not None else 0
    hi_idx = np.searchsorted(x_all, plot_hi, side='left') if plot_hi is not None else -1
    ## cut all data to these indexes
    x, y, eyl, eyh, ids = (x_all[lo_idx:hi_idx], y_all[lo_idx:hi_idx],
                                eyl_all[lo_idx:hi_idx], eyh_all[lo_idx:hi_idx],
                                ids[lo_idx:hi_idx])
    ## for later see how many of the data sources this leaves:
    unique_ids = list(set(ids))

    ## fit limits variables if they were None eariler, now use the data points to get them:
    plot_lo = plot_lo or np.min(x)*0.9
    plot_hi = plot_hi or np.max(x)*1.1

    ## - things for model/pull plotting not needed if only plotting the data:
    if not data_only:
        ## - calculate model value smoothly across plot range
        grid = np.linspace(plot_lo - 0.05, plot_hi + 0.05, 5000)
        kinematics = precompute_kinematics(grid, setup)

        Rtot, Rres, Rbg = model(kinematics)               ## still calling Rxxx for minimal code changes
        Rtot, Rres, Rbg = Rtot.real, Rres.real, Rbg.real   ## drop the im parts just in case

        ##  - calculate pull distribution
        ## calculate model value at each datapoint for pulls
        kinematics_atData = precompute_kinematics(x, setup)
        Rtot_atData = model(kinematics_atData)[0].real           ## total only, for the pulls
        ## choose the right sigma
        pull_sigma = np.where(Rtot_atData >= y, eyh, eyl)
        pulls = (Rtot_atData - y) / pull_sigma
        ## colour code the pull point
        pull_colours = ['limegreen' if v <= 1 else 'forestgreen' if 1 < v <= 3
                            else 'goldenrod' if 3 < v <= 5 else 'crimson' for v in np.abs(pulls)]

        fig, axis = plt.subplots(2, 1, figsize=(11, 7.5*0.75), sharex=True,
                                    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.06})
        ax = axis[0]
    elif data_only:
        fig, axis = plt.subplots(1, 1, figsize=(11, 7.5))
        ax = axis
        grid = [plot_lo, plot_hi]
    else:
        print(f"\033[1;92;47m[REPORT ERROR]\033[0m Argument data_only should be True/False, not {data_only}")

    ##  - plot the data
    markers = ['o', 'v', 's', 'P', '*'] ## expect less than 5 sources for now
    datacolours = ['black', 'midnightblue', 'indigo'] ## expect less than 5 sources for now
    for this_id in unique_ids: ## assume the ids are [0, 1, 2,....] as set up to be like this
        this_idx = np.where(ids==this_id)
        this_sourcetex = plot_cfg["source_tex"][int(this_id)]
        this_x, this_y, this_eyl, this_eyh = x[this_idx], y[this_idx], eyl[this_idx], eyh[this_idx]
        ax.errorbar(this_x, this_y, yerr=[this_eyl, this_eyh], fmt=markers[int(this_id)], ms=4, color=datacolours[int(this_id)],
                    elinewidth=0.8, capsize=1.5, zorder=50, label="data ({source})".format(source=this_sourcetex))
   

    plot_baseline = baseline if mode=="inclusive" else 0.
    leg_baseline  = "light-quark baseline" if mode=="inclusive" else None
    ax.plot(grid, [plot_baseline]*len(grid), ":", color="mediumvioletred", lw=1.2, label=leg_baseline)
    if not data_only:
        ##  - plot the model
        ax.plot(grid, Rbg, "-.", color="mediumorchid", lw=1.3,label=r"non-resonant contribution")
        ax.plot(grid, Rres, "--", color="mediumpurple", lw=1.3, label=r"resonant contribution")
        ax.plot(grid, Rtot, "-", color="deeppink", lw=2.1, zorder=60, label=r"Fit result")
        ## plot the fit limits
        limitlabel = 'fit limit'
        if plot_cfg["fit_range"]["low"] > plot_lo:
            ax.axvline(plot_cfg["fit_range"]["low"], color='black', lw=1.2, ls='dotted', label=limitlabel)
            limitlabel = None
        if plot_cfg["fit_range"]["high"] < plot_hi:
            ax.axvline(plot_cfg["fit_range"]["high"], color='black', lw=1.2, ls='dotted', label=limitlabel)

    ax.set_xlim(plot_lo, plot_hi)
    ymin, ymax = ax.get_ylim()
    ymax = plot_cfg["limits"].get("vmax", ymin + (ymax - ymin) * 1.18)
    ymin = plot_cfg["limits"].get("vmin", ymin)
    ax.set_ylim(ymin, ymax)
    # ax.set_ylim(1.85, 5.4) ## to match prev code

    channel_idxs = setup.exc_ownidx[exc_idx] if exc_idx is not None else range(setup.N_ch) ##setup.channel_idxs
    zorder=0
    first_loop=True
    for i_c in channel_idxs: ## don't know where the ee (i.e. non-o-c) channels are
        m_threshold = setup.masses[i_c] + setup.masses2[i_c]
        if (m_threshold<plot_lo) or (m_threshold>plot_hi):
            print(f"\033[1;92m[REPORT INFO]\033[0m Channel {i_c} ({setup.names[i_c]}) with threshold {m_threshold} is out of plot range [{plot_lo}, {plot_hi}], omitting from plot")
        elif setup.excited[i_c]:
            print(f"\033[1;92m[REPORT INFO]\033[0m Channel {i_c} ({setup.names[i_c]}) is an a channel with same mass, different l, omitting from plot")
        else:
            ax.axvline(m_threshold, color="deepskyblue", ls="-.", lw=0.9, zorder=zorder)
            y_pos = ax.get_ylim()[1] * 0.945
            if not first_loop:
                if m_threshold-m_threshold_prev < 0.01:
                    y_pos -= 0.27
            ax.text(
                m_threshold, y_pos, setup.tex[i_c], rotation='vertical',
                ha="center", va="center", fontsize=9, color="deepskyblue",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=zorder
            )
            m_threshold_prev = m_threshold
            first_loop=False
        zorder+=1

    mass_names = {param_spec.names[i] for i in param_spec.res_mass_idx}
    for param, val in zip(param_spec.names, par):
        if param in mass_names:
            if (val<plot_lo) or (val>plot_hi):
                print(f"\033[1;92m[REPORT INFO]\033[0m resonance {param} with {val} is out of plot range [{plot_lo}, {plot_hi}], omitting from plot")
            else:
                ax.axvline(val, color="yellowgreen", ls="--", lw=0.8, zorder=zorder)
                ax.text(
                    val, ax.get_ylim()[1] * 0.99,"$"+param+"$", 
                    ha="center", va="top", fontsize=11, color="yellowgreen",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=zorder
                )
        zorder+=1
        
    if mode == "inclusive":
        ax.set_ylabel(r"$R = \sigma_{\rm had}/\sigma_{\mu\mu}$")
        ax.set_title(f"Coupled-channel K-matrix fit ({setup.N_ch} channels, "
                        f"{len(param_spec.res_mass_idx)} resonances)")
    elif mode == "exclusive":
        # ax.set_ylabel(r"$\sigma^{Born}(ee \to "+setup.tex[channel_idx].strip("$")+r")$ / nb")
        ax.set_ylabel(r"$\sigma^{Born}$ / nb")
        fs_tex = ",".join(setup.tex[i_c].replace('$', '') for i_c in setup.exc_ownidx[exc_idx] if not setup.excited[i_c]) ## stack all final states
        ax.set_title(r"$ee \to "+fs_tex+r"$"+f" : coupled-channel K-matrix fit ({setup.N_ch} channels, "
                        f"{len(param_spec.res_mass_idx)} resonances)")
    ax.legend(loc="upper right")

    if not data_only:
        # axis[1].bar(data_edges[:-1], pulls, width=0.8*data_widths, color=pull_colours,
                    # align='edge', edgecolor="none", zorder=5)
        axis[1].scatter(x, pulls, color=pull_colours, marker='+', s=50, zorder=5)
        axis[1].axhline(0., color='slategray', linewidth=0.75, linestyle='--', zorder=-10)
        axis[1].axhline(2., color='slategray', linewidth=0.75, zorder=-10, linestyle='--', alpha=0.5)
        axis[1].axhline(-2., color='slategray', linewidth=0.75, zorder=-10, linestyle='--', alpha=0.5)
        axis[1].set_ylim(-5, 5)
        axis[1].set_ylabel("(fit-data)/err")
        axis[1].set_xlim(plot_lo, plot_hi)
        axis[1].set_xlabel(r"$\sqrt{s}$  [GeV]", loc='right')

    #### - not updated for multiple modes, come back to later 01/12/2026
    # try:
    #     fval_annotation = r"  $\chi^{2}$     : "+f"{m.fval:.2f}\n"+r"$\chi^{2}$/ndof :    "+f"{m.fval/(len(x_all) - m.nfit):.2f}"
    #     axis[0].annotate(fval_annotation, (0.98,0.97), xycoords='axes fraction', va='top', ha='right', fontsize=13)
    # except TypeError:
    #     print(f"\033[1;92m[REPORT WARNING]\033[0m Unable to find fit quality metrics from minuit object, omitting annotation")
    key = "inclusive" if mode == "inclusive" else name
    if not data_only and n_points.get(key) and key in cost_breakdown:
        fval_annotation = (r"  $\chi^{2}$     : " + f"{cost_breakdown[key]:.2f}\n"
                        + r"$\chi^{2}$/N :    " + f"{cost_breakdown[key]/n_points[key]:.2f}")
        axis[0].annotate(fval_annotation, (0.98,0.03), xycoords='axes fraction', va='bottom', ha='right', fontsize=13)
    else:
        print(f"\033[1;92;40m[REPORT WARNING]\033[0m Not specified information needed for chi2 breakdown on plot for {mode}")

    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.08, hspace=0.06)

    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches='tight')
        print(f"\033[1;92m[REPORT INFO]\033[0m plot saved to {out_pdf}")
        plt.close(fig)
        return None
    else:
        return fig


def couplings_plot(m, param_spec, setup, config, vmax=None, out_pdf=None):
    """Heatmap of fitted resonance couplings g_{r,c}: rows = resonances
    (r = 1, 2, 3, ...), columns = coupling groups / channels
    (c = ee, DD, Dst, ...). Reads resonance labels and group names
    straight off param_spec.names, so it works for any number of
    resonances or channels without changes."""
 
    tex = [config['group_tex'][g] for g in setup.groups_set]
    resonances = [param_spec.names[i] for i in param_spec.res_mass_idx]
    resonances_masses = [np.round(m.values[r], 3) for r in resonances]
    resonances_tex = [f"${r}$ = {m}" for r,m in zip(resonances, resonances_masses)]
    
    z = np.full((param_spec.n_res, setup.N_g), np.nan)
    for c, group in enumerate(setup.groups_set):
        for r, l in enumerate(resonances):
            ## background has different coupling name syntax:
            label = l[2:] ## because they are of the form M_X
            name = f"g_{label}_{group}"
            if name in param_spec.names:
                z[r, c] = m.values[name]

    fig, ax = plt.subplots(figsize=(1.2*setup.N_g + 2, 0.9*param_spec.n_res + 2))
    vmax = np.nanmax(np.abs(z)) if vmax is None else vmax

    im = ax.imshow(z, cmap=my_cmap, vmin=-vmax, vmax=vmax, aspect="auto")
 
    ax.set_xticks(range(setup.N_g))
    ax.set_yticks(range(param_spec.n_res))
    # ax.set_yticklabels([f"resonance {label}" for label in labels])
    ax.set_xticklabels(tex)
    ax.set_yticklabels(resonances_tex)
    ax.set_xlabel("coupling group")
    ax.set_ylabel("resonance / GeV")
    ax.set_title(r"Fitted coupling constants $g^{r}_{c}$")
 
    for r in range(param_spec.n_res):
        for c in range(setup.N_g):
            if not np.isnan(z[r, c]):
                ax.text(c, r, f"{z[r, c]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(z[r, c]) > 0.6 * vmax else "black")
 
    fig.colorbar(im, ax=ax, label="coupling value")
    fig.tight_layout()
 
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches='tight')
        print(f"\033[1;92m[REPORT INFO]\033[0m coupling plot saved to {out_pdf}")
        return None
    else:
        return fig

def nonresonant_plot(m, param_spec, setup, config, vmax=None, out_pdf=None):
    """Heatmap of fitted non resonant contributions c_{i,j}: rows and cols
    are the coupling groups."""
 
    tex = [config['group_tex'][g] for g in setup.groups_set]
    # resonances = [param_spec.names[i] for i in param_spec.res_mass_idx]
    # resonances_masses = [np.round(m.values[r], 3) for r in resonances]
    # resonances_tex = [f"${r}$ = {m}" for r,m in zip(resonances, resonances_masses)]

    z = np.full((setup.N_g, setup.N_g), np.nan)
    for r in range(setup.N_g):
        for c in range(r+1):
            name = f"c_{r}_{c}"
            z[r, c] = m.values[name]
            z[c, r] = m.values[name]

    fig, ax = plt.subplots(figsize=(1.2*setup.N_g + 2, 0.9*setup.N_g + 2))
    vmax = np.nanmax(np.abs(z)) if vmax is None else vmax

    im = ax.imshow(z, cmap=my_cmap, vmin=-vmax, vmax=vmax, aspect="auto")
 
    ax.set_xticks(range(setup.N_g))
    ax.set_yticks(range(setup.N_g))
    ax.set_xticklabels(tex)
    ax.set_yticklabels(tex)
    ax.set_xlabel("coupling groups")
    ax.set_title(r"Fitted nonresonant contributions $c_{i,j}$")
 
    for r in range(setup.N_g):
        for c in range(r+1):
            if not np.isnan(z[r, c]):
                ax.text(c, r, f"{z[r, c]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(z[r, c]) > 0.6 * vmax else "black")
                ax.text(r, c, f"{z[r, c]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(z[r, c]) > 0.6 * vmax else "black")
 
    fig.colorbar(im, ax=ax, label="coupling value")
    fig.tight_layout()
 
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches='tight')
        print(f"\033[1;92m[REPORT INFO]\033[0m coupling plot saved to {out_pdf}")
        plt.close(fig)
        return None
    else:
        return fig
 
def plot_covariance(m, param_spec, out_pdf=None):
    """Heatmap of the fit's parameter correlation matrix,
    as computed by Minuit.hesse(). Rows/columns are parameters in
    param_spec.names order."""

    if m.covariance is None:
        raise RuntimeError("Minuit has no covariance matrix -- call m.hesse() first "
                            "(KMatrixFit.run() already does this before returning)")
 
    ## remove all fixed variables:
    free = [i for i, name in enumerate(param_spec.names) if not m.fixed[name]]
    corr = m.covariance[np.ix_(free, free)].correlation()

    ## get the names of these parameters
    names = [param_spec.names[f] for f in free]
    n = len(names)

    fig, ax = plt.subplots(figsize=(0.55*n + 3, 0.55*n + 3))
    vlim = 1.
    im = ax.imshow(corr, cmap=my_cmap, vmin=-vlim, vmax=vlim)
 
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, rotation=45, fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=8)
 
    fig.colorbar(im, ax=ax, label="correlation", shrink=0.8)
    fig.tight_layout()
 
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches='tight')
        print(f"\033[1;92m[REPORT INFO]\033[0m correlation plot saved to {out_pdf}")
        plt.close(fig)
        return None
    else:
        return fig


####### ------- CHEW MANDELSTAM SAVING ------- ######

## ---- extra plot settings ---- ##
real_style = {"label": "Real part", "c": "deeppink"}
imag_style = {"label": "Imag part", "c": "forestgreen", "linestyle": "-."}
threshold_style = {"label": R"$s_\mathrm{thr}$", "c": "deepskyblue", "linewidth": 0.9, "linestyle":"dotted"}

## ---- plot the function ---- ##
def make_CM_plot(cm_vals, s_vals, m1_val, m2_val, oam_val, channelname, out_pdf=None):
    # - don't want to set of a warning when we split up the real and imag parts of cm_vals:
    warnings.filterwarnings('ignore', category=np.exceptions.ComplexWarning)

    X = ['S', 'P', 'D', 'F', 'G', 'H', 'K'][oam_val]
    s_thr = s_threshold(m1_val, m2_val)

    fig, ax = plt.subplots(figsize=(6, 4))
    # - x axis
    ax.axhline(0, color="black", linewidth=0.75)
    # - mark the s_threshold
    ax.axvline(s_thr, **threshold_style)
    # - plot the components
    ax.plot(s_vals, cm_vals.real, alpha=0.7, **real_style)
    ax.plot(s_vals, cm_vals.imag, alpha=0.7, **imag_style)

    # - graphics:
    ax.legend()
    ax.set_xlim(np.min(s_vals), np.max(s_vals))
    ax.set_xlabel(r"$s$ [GeV$^2$]", loc='right')
    ax.set_ylabel(r"$\Sigma(s)$", rotation=90, fontsize=20) ##text renders smaller
    ax.set_title(f"Chew Mandelstam function for {channelname} {X}-wave:\n$L={oam_val}$, $m_1={m1_val:.2f}$, $m_2={m2_val:.2f}$", fontsize=17)

    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches='tight')
        print(f"\033[1;91m[CM INFO]\033[0m plot saved to {out_pdf}")
        return None
    else:
        return fig

## ---- save the table ---- ##
def save_lookup_table(cm_vals, s_vals, out_txt=None):
    save_info = np.vstack([cm_vals, s_vals])
    if out_txt is not None:
        np.savetxt(out_txt, save_info)
        print(f"\033[1;91m[CM INFO]\033[0m lookup table saved to {out_txt}")
        return None
    else:
        return save_info


## ---- create subplot structure to print on multiple pages ---- ##
## (copied from another project)
def multipage_plot_layout(n, minCols=4, minRows=5):
    listOfPages = []
    while n>0:
        if len(listOfPages) == 0:
            nCols = min(n, minCols)
        else:
            nCols = 4
        nRows = min(int(np.ceil(n/nCols)), minRows)
        listOfPages.append( {'nCols':nCols, 'nRows':nRows} )
        n -= nCols*nRows
    return listOfPages
