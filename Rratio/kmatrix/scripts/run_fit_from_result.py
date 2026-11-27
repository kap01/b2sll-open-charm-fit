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

    ## load fit conditions and result
    conditions = load_fit_conditions(f"{RUNNING_PATH}/{args.ref}/fit_conditions.txt")
    result_dict = load_fit_result(f"{RUNNING_PATH}/{args.ref}/fit_result.txt")
    try:
        config["constants"]["z0"]  = conditions["constants"]["z0"]
        config["fit"]["fit_range"] = conditions["fit"]["fit_range"]
        for i, c in enumerate(conditions["channels"]):
            for k in ("name", "mass", "oam", "coupling_group"):
                config["channels"][i][k] = conditions["channels"][i][k]
    except Exception:
        raise ValueError(f"\033[1;93m[LOAD ERROR]\033[0m Mismatch in config and conditions dict structure, check channels, z0 and fit range.\n") from None

    setup = build_channel_setup(config)
    param_spec = build_parameter_spec(config, setup)

    ## check resonances number is correct
    if conditions["resonances"] != param_spec.n_res:
        raise ValueError(f"\033[1;93m[LOAD ERROR]\033[0m Mismatch in number of resonances from results file and config.\n")


    ## load data + set up output
    rootfiles = [USER_PATH+p for p in config["paths"]["data_path"]]
    data = load_data(rootfiles, config['fit']['fit_range'], return_id=False)
    outfolder = config["paths"]["save_path"] + f"/jitter_{args.seed}"
    makedirs(outfolder, exist_ok=True)

    ## check same parameters in results dict and param spec:
    if list(result_dict["values"].keys()) != list(param_spec.names):
        raise ValueError(f"\033[1;93m[LOAD ERROR]\033[0m Mismatch in parameters from results file and config.\n")

    ## overwrite all the start values in param_spec to the fit result + jitter
    seed = args.seed
    floor = 0.001 ## if err < floor => use floor
    jitterer = np.random.default_rng(seed)
    for i, name in enumerate(param_spec.names):
        this_val, this_err = result_dict["values"][name], result_dict["errors"][name]
        if this_err is None:
            param_spec.limits[i] = "FIXED"
        else:
            this_err = floor if this_err < floor else this_err
            this_val_jittered = jitterer.normal(loc=this_val, scale=this_err)
            param_spec.start[i] = this_val_jittered

    ## set up the fit, it will never know about the jittering, just treat as a normal fit
    fit_cfg = config.get("fit", {})
    fitter = KMatrixFit(data, param_spec, setup)
    save_conditions(param_spec, setup,  config['fit']['fit_range'], out_txt=f"{outfolder}/fit_conditions.txt")

    ## run the fit!
    best = fitter.run(n_starts=fit_cfg.get("n_starts", 6),   ## execute the multi-start MIGRAD loop
                      seed=fit_cfg.get("seed", 1),
                      jitter=fit_cfg.get("jitter"))

    ## sanity check - is the complex part of R_model = 0?
    R = fitter.evaluate(data[0])
    if not np.all(R.imag == 0):
        print("\033[1;93m[FITTER WARNING]\033[0m ***WARNING***")
        print("              check the R_model as it is returning some complex values")

    ## what is the biggest coupling to set the scale in a minute?
    par = [best.values[name] for name in param_spec.names]
    bare_masses, g, c, baseline = param_spec.unpack(par)
    max_coupling = max(np.nanmax(abs(g)), np.nanmax(abs(c)))

    ## save output                       
    report(best, fitter.status, param_spec, data, out_txt=f"{outfolder}/fit_result.txt")
    limit_warning(best, param_spec) ## after the above function as report is a big chunk of text in the terminal
    make_plot(best, param_spec, setup, config, out_pdf=f"{outfolder}/fit_result.pdf")
    couplings_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{outfolder}/couplings.pdf")
    nonresonant_plot(best, param_spec, setup, config['plotting'], vmax=max_coupling, out_pdf=f"{outfolder}/nonresonant.pdf")
    plot_covariance(best, param_spec, out_pdf=f"{outfolder}/correlations.pdf")
