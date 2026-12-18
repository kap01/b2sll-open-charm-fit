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
    today = "2026_12_17" ## "2026_11_12" ## set to the day you did the fit
    today_out = "2026_12_17" ## "2026_11_12" ## set to the day you want to save this new plot in
    CONFIG_FILE = USER_PATH + "kmatrix/config/job_configs/inclusive_only.yml"
    outfolder = None ## if none will take from config
    outfolder_out = None ## if none will take from config
    match_conditions = False ## true or false to match conditions to the one in outfolder

    config = load_config(CONFIG_FILE)
    try:
        validate_config(config)
    except ValueError as e:
        print(e)
        raise SystemExit(1) from None ## will still make noisy printout if in interactive mode (python -i run_fit.py)

    ## read/write from the config outfolder id or manually set above
    outfolder = outfolder or config["paths"]["save_path"]
    outfolder_out = outfolder_out or config["paths"]["save_path"]

    setup = build_channel_setup(config)
    param_spec = build_parameter_spec(config, setup)

    if match_conditions:
        conditions = load_fit_conditions(f"{today}/{outfolder}/fit_conditions.txt")
        ## overwrite each thing from fit_coniditions into the config dict, if there is a mismatch, raise an error
        try:
            config["constants"]["z0"] = conditions["constants"]["z0"]
            config["fit"]["fit_range"] = conditions["fit"]["fit_range"] ## now nested inclusive/exclusive
            for i, c in enumerate(conditions["channels"]):
                for k in ("name", "mass", "oam", "coupling_group"):
                    config["channels"][i][k] = conditions["channels"][i][k]
        except:
            raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m Mismatch in config and conditions dict structure, check channels, z0 and fit range.\n")

        ## check resonances number is correct
        if conditions["resonances"] != param_spec.n_res:
            raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m Mismatch in number of resonances from results file and config.\n")

    ## load the data - after the conditions, so the fit ranges match those used in the fit
    inclusive_datafiles = config["paths"]["data_path"].get("inclusive") or []
    exclusive_datafiles = {name: paths for name, paths in (config["paths"]["data_path"].get("exclusive") or {}).items() if paths}
    if len(inclusive_datafiles) > 0:
        try:
            inclusive_datafiles_full = [USER_PATH+p for p in inclusive_datafiles]
            fr = config['fit'].get('fit_range', {}).get('inclusive', None)
            inc_data = load_data(inclusive_datafiles_full, config['fit']['fit_range']['inclusive'], return_id=False)
        except ValueError as e:
            print(e)
            raise SystemExit(1)
    else:
        inc_data = None
    if len(exclusive_datafiles) > 0:
        exc_data = {}
        try:
            for name in exclusive_datafiles.keys():
                i_channel = setup.names.index(name)
                exclusive_datafiles_full = [USER_PATH+p for p in exclusive_datafiles[name]]
                fit_range = config['fit']['fit_range']['exclusive'][name]
                exc_data[i_channel] = load_data(exclusive_datafiles_full, fit_range, return_id=False)
        except ValueError as e:
            print(e)
            raise SystemExit(1)
    else:
        exc_data = None

    makedirs(today_out+'/'+outfolder, exist_ok=True)

    ## setup fitter
    fitter = KMatrixFit(inc_data, exc_data, param_spec, setup)

    ## load the fit! 
    result_dict = load_fit_result(f"{today}/{outfolder}/fit_result.txt")
    best = fitter.new_minuit()     ## when fitting best is the minuit object returned by running the fit
    ## check same parameters in results dict and param spec:
    if list(result_dict["values"].keys()) != list(best.parameters):
        raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m Mismatch in parameters from results file and config.\n")

    for name, val in result_dict["values"].items():
        best.values[name] = val
    for name, err in result_dict["errors"].items():
        if err is not None:
            best.errors[name] = err

    ## what is the biggest coupling to set the scale in a minute?
    par = [best.values[name] for name in param_spec.names]
    bare_masses, g, c, baseline = param_spec.unpack(par)
    max_coupling = max(np.nanmax(abs(g)), np.nanmax(abs(c)))
    ## calculate the current fval per mode for reporting:
    cost_breakdown = fitter.cost.breakdown(par)

    ## save output                       
    if inc_data is not None:
        make_plot(best, param_spec, setup, config, mode="inclusive", n_points=fitter.n_points, cost_breakdown=cost_breakdown, out_pdf=f"{today_out}/{outfolder}/fit_result_replot_inclusive.pdf")
    if exc_data is not None:
        for i_channel in exc_data.keys():
            make_plot(best, param_spec, setup, config, mode="exclusive", channel_idx=i_channel, n_points=fitter.n_points, cost_breakdown=cost_breakdown, out_pdf=f"{today_out}/{outfolder}/fit_result_replot_exclusive_{setup.names[i_channel]}.pdf")
    # couplings_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{today}/{outfolder}/redo_fits/couplings.pdf")
    # nonresonant_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{today}/{outfolder}/redo_fits/nonresonant.pdf")
    # plot_covariance(best, param_spec, out_pdf=f"{today}/{outfolder}/correlations.pdf")