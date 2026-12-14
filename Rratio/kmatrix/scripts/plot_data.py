#!/usr/bin/env python3
"""
Plot every data source listed in the config with reporting.make_plot, then exit.
"""

from datetime import datetime
from os import makedirs

## point to the src files
import sys
PROJECT_ROOT = "/users/sd22284/b2sll_open_charm/repo/Rratio/kmatrix/src/"
sys.path.insert(0, str(PROJECT_ROOT))

from loading   import USER_PATH, load_config, validate_config, build_channel_setup
from fitting   import build_parameter_spec, KMatrixFit
from reporting import make_plot



if __name__ == "__main__":
    CONFIG_FILE = USER_PATH + "kmatrix/config/working_config.yml"

    config = load_config(CONFIG_FILE)
    try:
        validate_config(config)
    except ValueError as e:
        print(e)
        raise SystemExit(1) from None ## will still make noisy printout if in interactive mode (python -i plot_data.py)

    setup = build_channel_setup(config)
    param_spec = build_parameter_spec(config, setup)

    outfolder = config["paths"]["save_path"]

    today = datetime.now().strftime("%Y_%m_%d")
    makedirs(today+'/'+outfolder, exist_ok=True)

    ## which sources are in the config
    inclusive_datafiles = config["paths"]["data_path"].get("inclusive") or []
    exclusive_datafiles = {name: paths for name, paths in (config["paths"]["data_path"].get("exclusive") or {}).items() if paths}

    ## dummy fitter
    fitter = KMatrixFit(None, None, param_spec, setup)
    best = fitter.new_minuit()


    ## inclusive: one plot
    if len(inclusive_datafiles) > 0:
        make_plot(best, param_spec, setup, config, mode="inclusive", out_pdf=f"{today}/{outfolder}/data_inclusive.pdf", data_only=True)
    else:
        print("\033[1;93m[PLOT INFO]\033[0m No inclusive datafiles found in config")

    ## exclusive: one plot per channel that has data
    if len(exclusive_datafiles) > 0:
        for name in exclusive_datafiles.keys():
            make_plot(best, param_spec, setup, config, mode="exclusive", channel_idx=setup.names.index(name),
                      out_pdf=f"{today}/{outfolder}/data_exclusive_{name}.pdf", data_only=True)
    else:
        print("\033[1;93m[PLOT INFO]\033[0m No exclusive datafiles found in config")