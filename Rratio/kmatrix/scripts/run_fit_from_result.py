#!/usr/bin/env python3
"""
Driver script for the generalised coupled-channel K-matrix fit.

Version for batch submission jittering around an existing fit result
to explore the local likelihood profile
Currently set up to look for better minima fiven a status =/=0 fit
"""

import argparse
import numpy as np
from os import makedirs
from time import time

## point to the src files
from pathlib import Path
import sys
PROJECT_ROOT = "/users/sd22284/b2sll_open_charm/repo/Rratio/kmatrix/src/"
sys.path.insert(0, str(PROJECT_ROOT))

from loading   import USER_PATH, RUNNING_PATH, load_config, validate_config, build_channel_setup, load_data, load_fit_result, load_fit_conditions
from fitting   import build_parameter_spec, KMatrixFit
from reporting import *



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the generalised coupled-channel K-matrix fit.")
    parser.add_argument("--config", help="Path to the config YAML file")
    parser.add_argument("--seed", type=int, default=None, help="Seed for the jitter")
    parser.add_argument("--ref", type=str, default=None, help="Outfolder of the reference fit result, including date")
    args = parser.parse_args()

    ## config with the same structure you expect
    CONFIG_FILE = USER_PATH + args.config

    config = load_config(CONFIG_FILE)
    try:
        validate_config(config)
    except ValueError as e:
        print(e)
        raise SystemExit(1) from None ## will still make noisy printout if in interactive mode

    setup = build_channel_setup(config)
    param_spec = build_parameter_spec(config, setup)

    ## outfolder
    outfolder = config["paths"]["save_path"] + f"/jitter_{args.seed}"
    makedirs(outfolder, exist_ok=True)

    ## load fit conditions and result
    if args.ref != None:
        print(f"\033[1;94m[RUN INFO]\033[0m Matching conditions with file at {RUNNING_PATH}/{args.ref}/fit_conditions.txt")
        conditions = load_fit_conditions(f"{RUNNING_PATH}/{args.ref}/fit_conditions.txt")
        result_dict = load_fit_result(f"{RUNNING_PATH}/{args.ref}/fit_result.txt")
        try:
            config["constants"]["z0"]  = conditions["constants"]["z0"]
            config["fit"]["fit_range"] = conditions["fit"]["fit_range"]
            for i, c in enumerate(conditions["channels"]):
                for k in ("name", "mass", "oam", "coupling_group"):
                    config["channels"][i][k] = conditions["channels"][i][k]
        except Exception:
            raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m Mismatch in config and conditions dict structure, check channels, z0 and fit range.\n") from None

        ## check resonances number is correct
        if conditions["resonances"] != param_spec.n_res:
            raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m Mismatch in number of resonances from results file and config.\n")
        ## check same parameters in results dict and param spec:
        if list(result_dict["values"].keys()) != list(param_spec.names):
            raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m Mismatch in parameters from results file and config.\n")
    else: ## need to extract the jitter config if not using a result:
        print("\033[1;94;40m[RUN WARNING]\033[0m No ref file specified so not validating previous conditions")
        jitter = config["fit"]["jitter"] or {"mass": 0.02, "coupling": 0.4, "baseline": 0.0, "non_res":0.05}



    ## load the data - note structured to catch any generic error in loading the data
    ##                 and not run the fit, not just about the actual load of each file
    inclusive_datafiles = config["paths"]["data_path"].get("inclusive") or [] ## [USER_PATH+p for p in config["paths"]["data_path"].get("inclusive") or []]
    exclusive_datafiles = {name: paths for name, paths in (config["paths"]["data_path"].get("exclusive") or {}).items()  if paths} ##[[USER_PATH + p for p in paths] for paths in (config["paths"]["data_path"].get("exclusive") or {}).values()]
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
            # for i_exname, (exc_name, datafiles) in enumerate(exclusive_datafiles.items()): ##(i_p, p), fr in zip(enumerate(exclusive_datafiles), config['fit']['fit_range']['exclusive'].values()):
            for i_ex, exc_name in enumerate(setup.exclusive_names):
                # i_channel = setup.names.index(name)
                # i_channel = tuple(i_c for i_c, i_ex in enumerate(setup.exclusive_idxs) if i_ex == i_exname)
                ## -> would be i_channel = setup.exc_ownidx[i_ex] if needed it
                exclusive_datafiles_full =  [USER_PATH+p for p in exclusive_datafiles[exc_name]]
                fit_range = config['fit']['fit_range'].get('exclusive', {}).get(exc_name, None)
                this_data = load_data(exclusive_datafiles_full, fit_range, return_id=False)
                exc_data[i_ex] = this_data
        except ValueError as e:
            print(e)
            raise SystemExit(1)
    else:
        exc_data = None
    

    ## overwrite all the start values in param_spec to the fit result + jitter
    if args.seed is not None:
        print(f"\033[1;94m[RUN INFO]\033[0m Jittering start values with seed {args.seed}")
        floor = 0.001 ## if err < floor => use floor
        jitterer = np.random.default_rng(args.seed)
        for i, name in enumerate(param_spec.names):
            ## overwrite if something specified:
            if args.ref is not None:
                this_val, this_err = result_dict["values"][name], result_dict["errors"][name]
                if this_err is None:
                    param_spec.limits[i] = "FIXED"
            else:
                this_val = param_spec.start[i]
                this_err = jitter.get(param_spec.kind_of(i), 0.0)
            ## don't jitter if fixed:
            if param_spec.limits[i] != "FIXED":
                this_err = floor if this_err < floor else this_err
                this_val_jittered = jitterer.normal(loc=this_val, scale=this_err)
                if this_val_jittered < param_spec.limits[i][0]:
                    this_val_jittered = param_spec.limits[i][0]
                elif this_val_jittered > param_spec.limits[i][1]:
                    this_val_jittered = param_spec.limits[i][1]
                param_spec.start[i] = this_val_jittered
    else:
        print("\033[1;94;40m[RUN WARNING]\033[0m No seed specified so not jittering")

    ## set up the fit, it will never know about the jittering, just treat as a normal fit
    fit_cfg = config.get("fit", {})
    fitter = KMatrixFit(inc_data, exc_data, param_spec, setup)

    ## test the fit function
    start = time()
    start_vals = np.array(param_spec.start, dtype=float)
    test_cost = fitter.cost(start_vals)
    end = time()
    print(f"\033[1;96m[FITTER INFO]\033[0m Took {(end-start):2f}ms to evaluated the cost function for start values to {fitter.n_points['total']} data points with {len(start_vals)} parameters as:")
    print(f"              {test_cost} (or {test_cost/fitter.n_points['total']:.3f} per datapoint)")

    save_conditions(param_spec, setup, config['fit']['fit_range'], fitter.n_points, out_txt=f"{outfolder}/fit_conditions.txt")

    ## run the fit!
    best = fitter.run(n_starts=fit_cfg.get("n_starts", 6),   ## execute the multi-start MIGRAD loop
                      seed=fit_cfg.get("seed", 1),
                      jitter=fit_cfg.get("jitter"))

    ## sanity check - is the complex part of R_model = 0?
    if inc_data is not None:
        R_model = fitter.evaluate(inc_data[0], mode="inclusive") ## will be all inc and exc parts combined
        if not np.all(R_model.imag == 0):
            print("\033[1;96;40m[FITTER WARNING]\033[0m ***WARNING***")
            print("              check the R_model - it is returning some complex values")
    if exc_data is not None:
        for i_ex, data in exc_data.items():
            sigma_model = fitter.evaluate(data[0], mode="exclusive", i=setup.exc_ownidx[i_ex])
            if not np.all(sigma_model.imag == 0):
                print("\033[1;96;40m[FITTER WARNING]\033[0m ***WARNING***")
                print(f"              check sigma_model as exclusive mode {i_ex} ({setup.exclusive_names[i_ex]}) is returning some complex values")

    ## what is the biggest coupling to set the scale in a minute?
    par = [best.values[name] for name in param_spec.names]
    bare_masses, g, c, baseline = param_spec.unpack(par)
    max_coupling = max(np.nanmax(abs(g)), np.nanmax(abs(c)))

    ## calculate the current fval per mode for reporting:
    cost_breakdown = fitter.cost.breakdown(par)

    ## save output                       
    report(best, fitter.status, fitter.n_points, cost_breakdown, param_spec, out_txt=f"{outfolder}/fit_result.txt")
    limit_warning(best, param_spec) ## after the above function as report is a big chunk of text in the terminal
    if inc_data is not None:
        make_plot(best, param_spec, setup, config, mode="inclusive", n_points=fitter.n_points, cost_breakdown=cost_breakdown, out_pdf=f"{outfolder}/fit_result_inclusive.pdf")
    if exc_data is not None:
        for name in exc_data.keys():
            make_plot(best, param_spec, setup, config, mode="exclusive", channel_idx=name, n_points=fitter.n_points, cost_breakdown=cost_breakdown, out_pdf=f"{outfolder}/fit_result_exclusive_{setup.names[name]}.pdf")
    couplings_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{outfolder}/couplings.pdf")
    nonresonant_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{outfolder}/nonresonant.pdf")
    plot_covariance(best, param_spec, out_pdf=f"{outfolder}/correlations.pdf")
