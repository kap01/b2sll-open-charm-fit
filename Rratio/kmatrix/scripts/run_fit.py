#!/usr/bin/env python3
"""
Driver script for the generalised coupled-channel K-matrix fit.

All physics lives in physics.py, all config/data loading in
loading.py, all fit setup/execution in fit.py, and all
reporting/plotting in reporting.py. This script just wires them
together in order: load config -> build channel setup + parameter spec
-> load data -> setup fit -> run fit -> report + plot.
"""

from datetime import datetime
from os import makedirs
from time import time

## point to the src files 
from pathlib import Path
import sys
PROJECT_ROOT = "/users/sd22284/b2sll_open_charm/repo/Rratio/kmatrix/src/"
sys.path.insert(0, str(PROJECT_ROOT))

from loading   import USER_PATH, load_config, validate_config, build_channel_setup, load_data
from fitting   import build_parameter_spec, KMatrixFit
from reporting import *

if __name__ == "__main__":
    CONFIG_FILE = USER_PATH + "kmatrix/config/safe_config.yml"

    config = load_config(CONFIG_FILE)
    try:
        validate_config(config)
    except ValueError as e:
        print(e)
        raise SystemExit(1) from None ## will still make noisy printout if in interactive mode (python -i run_fit.py)

    setup = build_channel_setup(config)
    param_spec = build_parameter_spec(config, setup)

    outfolder = config["paths"]["save_path"]

    today = datetime.now().strftime("%Y_%m_%d")
    makedirs(today+'/'+outfolder, exist_ok=True)

    ## load the data - note structured to catch any generic error in loading the data
    ##                 and not run the fit, not just about the actual load of each file
    nEvents = 0
    inclusive_datafiles = config["paths"]["data_path"].get("inclusive") or [] ## [USER_PATH+p for p in config["paths"]["data_path"].get("inclusive") or []]
    exclusive_datafiles = {name: paths for name, paths in (config["paths"]["data_path"].get("exclusive") or {}).items()  if paths} ##[[USER_PATH + p for p in paths] for paths in (config["paths"]["data_path"].get("exclusive") or {}).values()]
    if len(inclusive_datafiles) > 0:
        try:
            inclusive_datafiles_full = [USER_PATH+p for p in inclusive_datafiles]
            fr = config['fit'].get('fit_range', {}).get('inclusive', None)
            inc_data = load_data(inclusive_datafiles_full, config['fit']['fit_range']['inclusive'], return_id=False)
            nEvents += len(inc_data[0])
        except ValueError as e:
            print(e)
            raise SystemExit(1)
    else:
        inc_data = None
    if len(exclusive_datafiles) > 0:
        exc_data = {}
        try:
            # for i_exname, (exc_name, datafiles) in enumerate(exclusive_datafiles.items()): ##(i_p, p), fr in zip(enumerate(exclusive_datafiles), config['fit']['fit_range']['exclusive'].values()):
            for i_ex, exc_name in enumerate(setup.exclusive_names):
                # i_channel = setup.names.index(name)
                # i_channel = tuple(i_c for i_c, i_ex in enumerate(setup.exclusive_idxs) if i_ex == i_exname)
                ## -> would be i_channel = setup.exc_ownidx[i_ex] if needed it
                exclusive_datafiles_full =  [USER_PATH+p for p in exclusive_datafiles[exc_name]]
                fit_range = config['fit']['fit_range'].get('exclusive', {}).get(exc_name, None)
                this_data = load_data(exclusive_datafiles_full, fit_range, return_id=False)
                exc_data[i_ex] = this_data
                nEvents += len(this_data[0])
        except ValueError as e:
            print(e)
            raise SystemExit(1)
    else:
        exc_data = None

    ## get the number of datapoints
    # nEvents = len(inc_data[0]) if inc_data is not None else 0
    # for _, data in (exc_data.items() or {}):
    #     nEvents += len(data[0]) or 0

    ## setup fitter
    fit_cfg = config.get("fit", {})
    fitter = KMatrixFit(inc_data, exc_data, param_spec, setup)

    ## test the fit function
    start = time()
    start_vals = np.array(param_spec.start, dtype=float)
    test_cost = fitter.cost(start_vals)
    end = time()
    print(f"\033[1;93m[FITTER INFO]\033[0m Took {(end-start):2f}ms to evaluated the cost function for start values to {fitter.n_points['total']} data points with {len(start_vals)} parameters as:")
    print(f"              {test_cost} (or {test_cost/fitter.n_points['total']:.3f} per datapoint)")

    save_conditions(param_spec, setup, config['fit']['fit_range'], fitter.n_points, out_txt=f"{today}/{outfolder}/fit_conditions.txt")

    ## run the fit!
    # best = fitter.run(n_starts=fit_cfg.get("n_starts", 6),   ## execute the multi-start MIGRAD loop
    #                    seed=fit_cfg.get("seed", 1),
    #                    jitter=fit_cfg.get("jitter"))
    best = fitter.new_minuit()

    ## sanity check - is the complex part of the total PDF = 0?
    if inc_data is not None:
        R_model = fitter.evaluate(inc_data[0], mode="inclusive") ## will be all inc and exc parts combined
        if not np.all(R_model.imag == 0):
            print("\033[1;93m[FITTER WARNING]\033[0m ***WARNING***")
            print("              check the R_model - it is returning some complex values")
    if exc_data is not None:
        # for i_exc, x_exc in enumerate(list(exc_data.values())[:][0]):
        for i_ex, data in exc_data.items():
            sigma_model = fitter.evaluate(data[0], mode="exclusive", i=setup.exc_ownidx[i_ex])
            if not np.all(sigma_model.imag == 0):
                print("\033[1;93m[FITTER WARNING]\033[0m ***WARNING***")
                print(f"              check sigma_model as exclusive mode {i_ex} ({setup.exclusive_names[i_ex]}) is returning some complex values")

    ## what is the biggest coupling to set the scale in a minute?
    par = [best.values[name] for name in param_spec.names]
    bare_masses, g, c, baseline = param_spec.unpack(par)
    max_coupling = max(np.nanmax(abs(g)), np.nanmax(abs(c)))

    ## save output                       
    # save_conditions(param_spec, setup, config['fit']['fit_range'], inc_data=inc_data, exc_data=exc_data, out_txt=f"{today}/{outfolder}/fit_conditions.txt")
    report(best, fitter.status, fitter.n_points, param_spec, out_txt=f"{today}/{outfolder}/fit_result.txt")
    limit_warning(best, param_spec) ## after the above function as report is a big chunk of text in the terminal
    if inc_data is not None:
        make_plot(best, param_spec, setup, config, mode="inclusive", out_pdf=f"{today}/{outfolder}/fit_result_inclusive.pdf")
    if exc_data is not None:
        for i_ex in exc_data.keys(): ##range(setup.N_ex): ##
            make_plot(best, param_spec, setup, config, mode="exclusive", exc_idx=i_ex, out_pdf=f"{today}/{outfolder}/fit_result_exclusive_{setup.exclusive_names[i_ex]}.pdf")
    couplings_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{today}/{outfolder}/couplings.pdf")
    nonresonant_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{today}/{outfolder}/nonresonant.pdf")
    plot_covariance(best, param_spec, out_pdf=f"{today}/{outfolder}/correlations.pdf")