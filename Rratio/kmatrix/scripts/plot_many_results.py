from os import makedirs

## point to the src files 
from pathlib import Path
import sys
PROJECT_ROOT = "/users/sd22284/b2sll_open_charm/repo/Rratio/kmatrix/src/"
sys.path.insert(0, str(PROJECT_ROOT))

from loading   import USER_PATH, load_config, validate_config, build_channel_setup, load_data, load_fit_result, load_fit_conditions
from fitting   import build_parameter_spec, KMatrixFit
from reporting import *

if __name__ == "__main__":
    today = "2026_11_12" ## set to the day you did the fit
    CONFIG_FILE = USER_PATH + "kmatrix/config/job_configs/change_background.yml"

    config = load_config(CONFIG_FILE)
    plot_lo, plot_hi = config["plotting"]["limits"]["low"], config["plotting"]["limits"]["high"]
    try:
        validate_config(config)
    except ValueError as e:
        print(e)
        raise SystemExit(1) from None ## will still make noisy printout if in interactive mode (python -i run_fit.py)


    ## load the data
    rootfiles = [USER_PATH+p for p in config["paths"]["data_path"]]
    data = load_data(rootfiles, config['fit']['fit_range'], return_id=True)

    makedirs(today+'/summary_plots3', exist_ok=True)

    ## set up plot - based on code from reporting.make_plot
    x_all, y_all, eyl_all, eyh_all, ids = data
    ## sort in terms of sqrt s value
    sorted_idx = np.argsort(x_all)
    ## shuffle all the data to be in sorted order
    x_all, y_all, eyl_all, eyh_all, ids = x_all[sorted_idx], y_all[sorted_idx], eyl_all[sorted_idx], eyh_all[sorted_idx], ids[sorted_idx]
    ## find the idx of lowest and highest elements to include
    lo_idx = np.searchsorted(x_all, plot_lo, side='left')
    hi_idx = np.searchsorted(x_all, plot_hi, side='left')
    ## cut all data to these indexes
    x, y, eyl, eyh, ids = (x_all[lo_idx:hi_idx], y_all[lo_idx:hi_idx],
                                eyl_all[lo_idx:hi_idx], eyh_all[lo_idx:hi_idx],
                                ids[lo_idx:hi_idx])
    ## for later see how many of the data sources this leaves:
    unique_ids = list(set(ids))

    ## set up plots
    fig, axis = plt.subplots(4, 1, figsize=(11, 11.5), sharex=True,
                            gridspec_kw={'height_ratios': [3, 1, 1, 1], 'hspace': 0.06})
    ax = axis[0]
    ##  - plot the data
    markers = ['o', 'v', 's', 'P', '*'] ## expect less than 5 sources for now
    datacolours = ['black', 'midnightblue', 'indigo'] ## expect less than 5 sources for now
    for this_id in unique_ids: ## assume the ids are [0, 1, 2,....] as set up to be like this
        this_idx = np.where(ids==this_id)
        this_sourcetex = config["plotting"]["source_tex"][int(this_id)]
        this_x, this_y, this_eyl, this_eyh = x[this_idx], y[this_idx], eyl[this_idx], eyh[this_idx]
        ax.errorbar(this_x, this_y, yerr=[this_eyl, this_eyh], fmt=markers[int(this_id)], ms=4, color=datacolours[int(this_id)],
                    elinewidth=0.8, capsize=1.5, zorder=50, label="data ({source})".format(source=this_sourcetex))


    # result_colours = ["darkmagenta", "deepskyblue", "limegreen"]
    result_colours = ["mediumblue", "dodgerblue", "deepskyblue"]
    result_lines = ['-', '--', '-.']
    ## loop through results

    for i_p, j in enumerate([39, 96, 120]): ## [24, 90, 143]): ##
        p = "/users/sd22284/b2sll_open_charm/running/2026_11_12/DD_full/jitter_{j}".format(j=j)
        ## load fit conditions
        conditions = load_fit_conditions(f"{p}/fit_conditions.txt")
        ## overwrite each thing from fit_coniditions into the config dict, if there is a mismatch, raise an error
        try:
            config["constants"]["z0"] = conditions["constants"]["z0"]
            config["fit"]["fit_range"] = conditions["fit"]["fit_range"]
            for i_c, c in enumerate(conditions["channels"]):
                for k in ("name", "mass", "oam", "coupling_group"):
                    config["channels"][i_c][k] = conditions["channels"][i_c][k]
        except:
            raise ValueError(f"\033[1;93m[LOAD ERROR]\033[0m Mismatch in config and conditions dict structure, check channels, z0 and fit range.\n")

        setup = build_channel_setup(config)
        param_spec = build_parameter_spec(config, setup)
        
        ## check resonances number is correct
        if conditions["resonances"] != param_spec.n_res:
            raise ValueError(f"\033[1;93m[LOAD ERROR]\033[0m Mismatch in number of resonances from results file and config.\n")

        ## calulate kinematics for the pull dist
        kinematics_atData = precompute_kinematics(x, setup)

        ## setup fitter
        fit_cfg = config.get("fit", {})
        fitter = KMatrixFit(data[:-1], param_spec, setup)

        ## load the fit! 
        result_dict = load_fit_result(f"{p}/fit_result.txt")
        best = fitter.new_minuit()     ## when fitting best is the minuit object returned by running the fit
        
        ## check same parameters in results dict and param spec:
        if list(result_dict["values"].keys()) != list(best.parameters):
            raise ValueError(f"\033[1;93m[LOAD ERROR]\033[0m Mismatch in parameters from results file and config.\n")

        for name, val in result_dict["values"].items():
            best.values[name] = val
        for name, err in result_dict["errors"].items():
            if err is not None:
                best.errors[name] = err

        ## calculate the R_model and add to plot - based on reporting.make_plot
        par = np.array([best.values[name] for name in param_spec.names])
        bare_masses, g, c, baseline = param_spec.unpack(par)
        ## - calculate model value smoothly across plot range
        grid = np.linspace(plot_lo - 0.05, plot_hi + 0.05, 5000)
        kinematics = precompute_kinematics(grid, setup)
        Rtot, Rres, Rbg = R_model_separated(bare_masses, g, c, baseline, kinematics, setup)
        Rtot, Rres, Rbg = Rtot.real, Rres.real, Rbg.real

        ##  - calculate pull distribution
        ## calculate model value at each datapoint for pulls
        Rtot_atData = R_model(bare_masses, g, c, baseline, kinematics_atData, setup)
        ## choose the right sigma
        pull_sigma = np.where(Rtot_atData >= y, eyh, eyl)
        pulls = (Rtot_atData - y) / pull_sigma
        ## colour code the pull point
        pull_colours = ['limegreen' if v <= 1 else 'forestgreen' if 1 < v <= 3
                            else 'goldenrod' if 3 < v <= 5 else 'crimson' for v in np.abs(pulls)]

        ##  - plot the model
        ## (split grid up into inside and outside the fit range)
        fit_lo, fit_hi = config["fit"]["fit_range"]["low"], config["fit"]["fit_range"]["high"]
        mask_low, mask_mid, mask_hi = grid<fit_lo, (grid>=fit_lo) & (grid<=fit_hi), grid>fit_hi
        # ax.plot(grid[mask_mid], Rtot[mask_mid], color=result_colours[i_p], ls=result_lines[i_p], lw=2.1, zorder=60, label=f"Fit {i_p}, $\chi^2$/ndf = {result_dict['chi2']}")
        ax.plot(grid, Rtot, color=result_colours[i_p], ls=result_lines[i_p], lw=2.1, zorder=60, label=f"Fit {j}, $\chi^2$/ndf = {result_dict['chi2']}")
        # ax.plot(grid[mask_low], Rtot[mask_low], color=result_colours[i_p], ls=result_lines[i_p], alpha=0.1, lw=2.1, zorder=60)
        # ax.plot(grid[mask_hi], Rtot[mask_hi], color=result_colours[i_p], ls=result_lines[i_p], alpha=0.1, lw=2.1, zorder=60)

        axis[i_p+1].scatter(x, pulls, color=pull_colours, marker='+', s=50, zorder=5)
        axis[i_p+1].axhline(0., color='slategray', linewidth=0.75, linestyle='--', zorder=-10)
        axis[i_p+1].axhline(2., color='slategray', linewidth=0.75, zorder=-10, linestyle='--', alpha=0.5)
        axis[i_p+1].axhline(-2., color='slategray', linewidth=0.75, zorder=-10, linestyle='--', alpha=0.5)
        axis[i_p+1].set_ylim(-5, 5)
        axis[i_p+1].set_ylabel(f"Fit {j}", color=result_colours[i_p])
        axis[i_p+1].set_xlim(plot_lo, plot_hi)
        axis[i_p+1].set_xlabel(r"$\sqrt{s}$  [GeV]", loc='right')



    ## finish up the plot:
    ax.set_xlim(plot_lo, plot_hi)
    ymin, ymax = ax.get_ylim()
    ymax = config["plotting"]["limits"].get("vmax", ymin + (ymax - ymin) * 1.18)
    ymin = config["plotting"]["limits"].get("vmin", ymin)
    ax.axvline(config["fit"]["fit_range"]["low"], color='black', lw=1.2, ls='dotted', label='fit limit')
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel(r"$R = \sigma_{\rm had}/\sigma_{\mu\mu}$")
    ax.set_title(f"Coupled-channel K-matrix fit ({setup.N_ch} channels, "
                    f"{len(param_spec.res_mass_idx)} resonances)")
    ax.legend(loc="upper right")

    plt.savefig(today+'/summary_plots3/all_fits_full.pdf')