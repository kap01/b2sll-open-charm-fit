import numpy as np
import uproot
from yaml import safe_load
from os import makedirs, listdir, devnull
from os.path import exists
import sys


USER_PATH = "/users/sd22284/b2sll_open_charm/repo/Rratio/"
RUNNING_PATH = "/users/sd22284/b2sll_open_charm/running/"
DEFAULT_FIT_RANGE = {"low":0., "high":100.}

def quietMode():
    sys.stdout = open(devnull, 'w')
def loudMode():
    sys.stdout = sys.__stdout__

## -------------------------------------------------------- CONFIG AND CHANNELS SETUP

class ChannelSetup:
    """Everything the physics functions need to know about the channels.
    Built once from the config and
    passed explicitly into every function below -- no module globals.

    Immutable by construction: after __init__ runs, attempting to reassign
    any field raises AttributeError, so a physics function can't silently
    mutate shared setup state that every other caller also depends on."""

    _fields = ("names", "masses", "masses2", "oam", "groups", "tex", "production_idx",
            "channel_idxs", "group_idxs", "exclusive_idxs", "groups_set", "z0",
            "penalty", "latest_CMs", "exclusive_names", "exc_ownidx", "excited")

    def __init__(self, names, masses, masses2, oam, groups, tex, production_idx,
                 channel_idxs, group_idxs, exclusive_idxs, groups_set, z0, penalty, 
                 latest_CMs, exclusive_names, exc_ownidx, excited):
        self.__dict__["names"] = names                         # channel names, index-aligned; for reporting/plotting only
        self.__dict__["masses"] = masses                       # (N_ch,) threshold mass of one leg of each channel - this first particle
        self.__dict__["masses2"] = masses2                     # (N_ch,) threshold mass of one leg of each channel - the second particle
        self.__dict__["oam"] = oam                             # (N_ch,) orbital angular momentum per channel (0 or 1)
        self.__dict__["groups"] = groups                       # (N_ch,) coupling-group name per channel, index-aligned
        self.__dict__["tex"] = tex                             # (N_ch,) tex for each of the channels to label on the plot
        self.__dict__["exclusive_idxs"] = exclusive_idxs       # (N_ch,) indices of the exclusive data matching the channel, None if there is no excl. data
        self.__dict__["group_idxs"] = group_idxs               # (N_ch,) indices of the group each channel uses, i.e. index version of groups
        self.__dict__["excited"] = excited                     # (N_ch,) True/False of if a channel is identical to another but a different o.a.m.
        self.__dict__["production_idx"] = production_idx       # index of the channel the photon couples to
        self.__dict__["channel_idxs"] = channel_idxs           # indices of channels summed over in R
        self.__dict__["groups_set"] = groups_set               # set of .groups, order preserved, matches index in group_idx
        self.__dict__["z0"] = z0                               # Blatt-Weisskopf radius parameter
        self.__dict__["penalty"] = penalty                     # Constants for the penalty term
        self.__dict__["latest_CMs"] = latest_CMs               # Store CM path here so can be used with build_CM_filename
        self.__dict__["exclusive_names"] = exclusive_names                 # (N_ex,) The names of the exclusive sources, expect the same as at least on the of the channels
        self.__dict__["exc_ownidx"] = exc_ownidx               # (N_ex,) Inversion of exclusive_idx - the tuple of the channel idxs each source refers to

    def __setattr__(self, name, value):
        raise AttributeError(
            f"ChannelSetup is immutable; cannot set '{name}' after construction")

    @property
    def N_ch(self):
        return len(self.names)

    @property
    def N_g(self):
        return len(set(self.groups))
    
    @property
    def N_ex(self):
        return len(self.exclusive_names)

    def __repr__(self):
        fields = ", ".join(f"{f}={getattr(self, f)!r}" for f in self._fields)
        return f"ChannelSetup({fields})"

    def __eq__(self, other):
        if not isinstance(other, ChannelSetup):
            return NotImplemented
        return all(
            np.array_equal(getattr(self, f), getattr(other, f))
            if isinstance(getattr(self, f), np.ndarray)
            else getattr(self, f) == getattr(other, f)
            for f in self._fields
        )


def load_config(path):
    with open(path, 'r') as infile:
        return safe_load(infile)


def validate_config(config):
    """Structural checks on the config, run before anything else touches it.
    Raises ValueError with a specific message on failure."""

    ## check all top-level keys present
    for key in ("channels", "resonances", "baseline", "non_resonant", "paths", "plotting", "constants", "fit"):
        if key not in config:
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m config is missing required top-level key '{key}'")

    ## check CM paths present
    if "CM_path" not in config["paths"]:
        raise ValueError("\033[1;93;40m[CONFIG WARNING]\033[0m No path for Chew Mandelstam lookup table specified")

    channels_cfg = config["channels"]
    resonances_cfg = config["resonances"]
    non_resonant_cfg = config["non_resonant"]
    datapath_cfg = config["paths"].get("data_path", None)
    fitrange_cfg = config["fit"].get("fit_range", {})

    ## ---------------------------------------------------------------- channels
    ## check at least 2 channels
    if len(channels_cfg) < 2:
        raise ValueError("\033[1;93;47m[CONFIG ERROR]\033[0m need at least two channels (one production, one open-charm)")

    ## check only 1 production channel - may remove for adding P-vector capacity
    n_production = sum(1 for c in channels_cfg if c.get("role", None) == "production")
    if n_production != 1:
        raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m exactly one channel must have role: production (found {n_production})")
    
    ## check channel names are unique, exclusive data is matched to channels by name
    channel_names = [c.get("name", None) for c in channels_cfg]
    if None in channel_names:
        raise ValueError("\033[1;93;47m[CONFIG ERROR]\033[0m every channel needs a name")
    duplicates = sorted({n for n in channel_names if channel_names.count(n) > 1})
    if duplicates:
        raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m channel names must be unique, found duplicates: {duplicates}")


    ## check coupling group specified for all non-prodution channels
    for c in channels_cfg:
        if c.get("role") != "production" and "coupling_group" not in c:
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m channel '{c.get('name', '?')}' needs a coupling_group")

    ## ---------------------------------------------------------------- (non) resonances
    ## check at least one resonances
    if len(resonances_cfg) < 1:
        raise ValueError("\033[1;93;47m[CONFIG ERROR]\033[0m need at least one resonance")

    ## check each resonances has a mass and list of couplings
    for r in resonances_cfg:
        if "label" not in r or "mass" not in r or "couplings" not in r:
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m malformed resonance entry: {r}")
    
    ## check all coupling groups have a channel
    r_cgs = []
    for r in resonances_cfg:
        for cg in r["couplings"].keys():
            if cg not in r_cgs:
                r_cgs.append(cg)
    c_cgs = list(set([c["coupling_group"] for c in channels_cfg]))
    for cg in r_cgs:
        if cg not in c_cgs:
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m coupling group '{cg}' used in resonances but does not belong to any channel")

    ## check non resonant matrices present + right shape (lower triangular, dim of N_groups x N_groups)
    N_g = len(c_cgs)
    for key in ["starts", "limits_lo", "limits_hi"]:
        try:
            mat = non_resonant_cfg[key]
        except KeyError:
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m Missing the setup {key} in the non_resonant contribution")
        ## check number of rows is correct:
        if len(mat) != N_g:
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m Malformed non_resonant {key} matrix, number of rows =/= number of coupling groups")
        for this_len, row in zip(range(1, N_g+1), mat):
            if len(row) != this_len:
                raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m Malformed non_resonant {key} matrix, number of columns =/= number of coupling groups")

    ## ---------------------------------------------------------------- data
    ## check data paths correct format
    ## overall a dict:
    if not isinstance(datapath_cfg, dict):
        raise ValueError("\033[1;93;47m[CONFIG ERROR]\033[0m paths.data_path must be a dict with keys 'inclusive' and/or 'exclusive' ")
    ## inclsuive is a list:
    inclusive_cfg = datapath_cfg.get("inclusive", None) or []
    if not isinstance(inclusive_cfg, list):
        raise ValueError("\033[1;93;47m[CONFIG ERROR]\033[0m paths.data_path.inclusive must be a list of files or empty")
    ## exclsuive is a dict:
    exclusive_cfg = datapath_cfg.get("exclusive", None) or {}
    if not isinstance(exclusive_cfg, dict):
        raise ValueError("\033[1;93;47m[CONFIG ERROR]\033[0m paths.data_path.exclusive must be a dict with keys of the channel or empty")
    ## exclsuive dict values are list:
    for mode, paths in exclusive_cfg.items():
        if paths is not None and not isinstance(paths, list):
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m paths.data_path.exclusive.{mode} must be a list of files or empty")

    ## and check there is actually some data somewhere
    has_inclusive = len(inclusive_cfg) > 0
    has_exclusive = any(paths for paths in exclusive_cfg.values())
    if not (has_inclusive or has_exclusive):
        raise ValueError("\033[1;93m[CONFIG ERROR]\033[0m No data paths found")
    elif not has_inclusive:
        print(f"\033[1;93m[LOAD INFO]\033[0m No inclusive datafiles found in config")
    elif not has_exclusive:
        print(f"\033[1;93m[LOAD INFO]\033[0m No exclusive datafiles found in config")

    ## ---------------------------------------------------------------- exclusive modes <-> channels
    ## check the exclusive names in the channels have real sources
    for c in channels_cfg:
        if c.get("exclusive_name", None) is not None:
            if c['exclusive_name'] not in exclusive_cfg.keys():
                raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m Channel {c['name']} has source {c['exclusive_name']} but this is not in the exclusive data modes")

    ## and check the exclusive modes data have a channel assigned
    for mode, paths in exclusive_cfg.items():
        has_channel = False
        for c in channels_cfg:
            if c.get("exclusive_name", None) == mode:
                has_channel = True
                break
        if not has_channel:
            raise ValueError(f"\033[1;93;47m[CONFIG ERROR]\033[0m Exclusive source {mode} has no assigned channels")

    ## ---------------------------------------------------------------- fit_range
    ## check fit range specified and if not set default to avoid needing to catch it being missing
    ## from config in the rest of the scripts
    lohi = ["low", "high"]
    for lh in lohi:
        if has_inclusive:
            if fitrange_cfg.get("inclusive", None) is None:
                fitrange_cfg["inclusive"] = {}
            if fitrange_cfg.get("inclusive", {}).get(lh, None) is None:
                fitrange_cfg["inclusive"][lh] = DEFAULT_FIT_RANGE[lh]
        if has_exclusive:
            if fitrange_cfg.get("exclusive", None) is None:
                fitrange_cfg["exclusive"] = {}
            for mode in exclusive_cfg.keys():
                if fitrange_cfg["exclusive"].get(mode, {}).get(lh, None) is None:
                    fitrange_cfg["exclusive"].setdefault(mode, {})[lh] = DEFAULT_FIT_RANGE[lh]


    print("\033[1;93m[CONFIG INFO]\033[0m passed validation")
    print("=" * 64)

    ## ---------------------------------------------------------------- plotting
    ## set up defualt source tex and plot limits key structure to not 

def build_channel_setup(config):
    """Turn config['channels'] + config['constants'] into a ChannelSetup."""
    channels_cfg = config["channels"]

    ## get the basic information from each channel
    names = tuple(c["name"] for c in channels_cfg)
    masses  = np.array([c["mass"] for c in channels_cfg], dtype=float)
    masses2 = np.array([c["mass2"] for c in channels_cfg], dtype=float)
    oam = np.array([c["oam"] for c in channels_cfg], dtype=int)
    tex = [c.get("tex", c["name"]) for c in channels_cfg]
    exclusive_mode = tuple(c.get("exclusive_name", None) for c in channels_cfg) ## this is the name of exc source channel's information, _names are the set of the names of the source
    excited = tuple(c.get("excited_channel", False) for c in channels_cfg)

    ## find the production channel (expect ee)
    production_idx = next(i for i, c in enumerate(channels_cfg) if c["role"] == "production") # already validated only one production channel

    ## find the coupling group for each channel
    groups = []
    for i, c in enumerate(channels_cfg):
        groups.append(c["coupling_group"])
    groups = tuple(groups)

    ## get the indicies of all non-production channels
    channel_idxs = tuple(i for i in range(len(channels_cfg)) if i != production_idx)

    ## list equivlanet to groups that is the idx of each group in order
    groups_set = list(dict.fromkeys(groups))
    group_idxs = []
    for g in groups:
        group_idxs.append(groups_set.index(g))

    ## find who is fitting to an exclusive mode
    ## (if all None that's fine, recall you pass an empty list / dict for inc / exc data and the fitter
    ## decides from this who is present for fitting)
    exclusive_cfg  = config["paths"]["data_path"].get("exclusive", None) or {}
    exclusive_names = [name for name, paths in exclusive_cfg.items() if paths]
    exclusive_idxs = tuple(exclusive_names.index(n) if n in exclusive_names else None for n in exclusive_mode) ## exclusive_name = item in the channel info, one index can be given to multiple channels
    ## equivalent information as exclusive_ids but inverted to access channels from source rather than source from channel
    exc_ownidx = [tuple(i_n for i_n in range(len(names)) if exclusive_mode[i_n]==ex) for ex in exclusive_names]

    constants = config.get("constants", {})
    ## physics constants
    if "z0" in constants:
        z0 = constants["z0"]
    elif "q0" in constants:
        z0 = 1.0 / constants["q0"]
    else:
        z0 = 3.0

    ## penalty term and default
    penalty = {"s": 9.0, "R_max": 3.55, "R_err": 0.36, "weight": 1.0} ## default penalty terms to be overwritten
    for c in constants:
        if "penalty_" in c:
            penalty[c.replace("penalty_", "")] = constants[c]

    latest_CMs = config["paths"]["CM_path"]

    return ChannelSetup(names=names, masses=masses, masses2=masses2, oam=oam, groups=groups, tex=tex, production_idx=production_idx,
                        channel_idxs=channel_idxs, group_idxs=group_idxs, exclusive_idxs=exclusive_idxs, groups_set=groups_set, z0=z0, 
                        penalty=penalty, latest_CMs=latest_CMs, exclusive_names=exclusive_names, exc_ownidx=exc_ownidx, excited=excited)


## -------------------------------------------------------- LOADING DATA FUNCTIONS
def load_root_data(path, graph="R"):
    """Raw (x, y, eyl, eyh) from a TGraphAsymmErrors in a single root file,
    no sorting or cropping applied."""
    g = uproot.open(path)[graph]
    x   = np.asarray(g.values("x"), dtype=float)
    y   = np.asarray(g.values("y"), dtype=float)
    eyl = np.asarray(g.errors("low", "y"), dtype=float)
    eyh = np.asarray(g.errors("high", "y"), dtype=float)
    return x, y, eyl, eyh

def load_csv_data(path, columns=("x", "y", "eyl", "eyh")):
    """Raw (x, y, eyl, eyh) from a single csv file with a header row,
    columns picked by name, no sorting or cropping applied."""
    table = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True)) ## atleast_1d in case of a single row
    x, y, eyl, eyh = (np.asarray(table[c], dtype=float) for c in columns)
    return x, y, eyl, eyh

DATA_LOADERS = {"root": load_root_data, "csv": load_csv_data}

def process_data(x, y, eyl, eyh, fit_range=None):
    """Sort the raw data in x, then keep only points with low < x < high."""
    fit_range = fit_range or DEFAULT_FIT_RANGE
    order = np.argsort(x, kind="stable")
    x, y, eyl, eyh = x[order], y[order], eyl[order], eyh[order]
    idx_lo = np.searchsorted(x, fit_range['low'], side='right')
    idx_hi = np.searchsorted(x, fit_range['high'], side='left')
    return x[idx_lo:idx_hi], y[idx_lo:idx_hi], eyl[idx_lo:idx_hi], eyh[idx_lo:idx_hi]

def load_data(paths, fit_range=None, return_id=False):
    """Load every file in paths with the loader matching its extension,
    sort + crop each to fit_range, and concatenate. ids records the index
    in paths that each point came from."""
    fit_range = fit_range or DEFAULT_FIT_RANGE
    x, y, eyl, eyh, ids = np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    for idx, p in enumerate(paths):
        ext = p.split('.')[-1]
        if ext not in DATA_LOADERS:
            raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m No loader for file type '{ext}' ({p}), "
                             f"             expected one of {list(DATA_LOADERS)}")
        try:
            data = DATA_LOADERS[ext](p)
        except:
            raise ValueError(f"\033[1;93;47m[LOAD ERROR]\033[0m Couldn't load the datafile at: \n             {p}"
                              "\ncheck file exists and is expected format")           

        this_x, this_y, this_eyl, this_eyh = process_data(*data, fit_range)
        this_id = np.full_like(this_x, idx)

        x = np.hstack([x, this_x])
        y = np.hstack([y, this_y])
        eyl = np.hstack([eyl, this_eyl])
        eyh = np.hstack([eyh, this_eyh])
        ids = np.hstack([ids, this_id])

    if not return_id:
        return x, y, eyl, eyh
    else:
        return x, y, eyl, eyh, ids


## -------------------------------------------------------- CHEW MANDELSTAMS

def build_cm_filename(setup, channel_idx, user_path=USER_PATH):
    if "eff_psi" in setup.names[channel_idx]: ## hardcoding that eff_psi_2S and eff_psi_3770 use the same CM function
        use_name = "eff_psi"
    else:
        use_name = setup.names[channel_idx]
    return user_path + setup.latest_CMs +f"chew_mands__z0_{setup.z0}__l_{setup.oam[channel_idx]}__{use_name}.txt"

def validate_cm_file(setup, user_path=USER_PATH):
    outfolder_txt = build_cm_filename(setup, 0, user_path).split("chew_mands")[0]
    if exists(outfolder_txt):
        existing_CMs = listdir(outfolder_txt)
        for i in range(setup.N_ch):
            filename = build_cm_filename(setup, i, USER_PATH).replace(outfolder_txt, "")
            if filename in existing_CMs:
                raise FileExistsError(f"""\033[1;91;47m[CM ERROR]\033[0m CM lookup table for \033[0;93m{setup.names[i]}\033[0m already exists in
                               \033[0;93m{outfolder_txt}\033[0m
                               will not overwrite, remove file, or channel from config""")
        print(f"\033[1;91m[CM INFO]\033[0m CM folder at \033[0;93m{outfolder_txt}\033[0m exists,")
        print("             but none of channels in config are present, will calculate all")
    else:
        print("\033[1;91m[CM INFO]\033[0m Making newfolder for CMs, all will be calculated")
        makedirs(outfolder_txt)
    return

def load_cm_vals(setup, channel_idx, user_path=USER_PATH):
    filename = build_cm_filename(setup, channel_idx, user_path)
    try:
        lookup_table = np.loadtxt(filename, dtype=complex)
    except:
        raise IOError(f"""\033[1;91;47m[CM ERROR]\033[0m Couldn't read CM lookup table at
\n\033[0;93m{filename}\033[0m,\n
                    check you have run plot_CM_functions?""") from None

    ref_s = np.sqrt(lookup_table[1].real)
    return ref_s, lookup_table[0]

## -------------------------------------------------------- LOAD SELF-PRODUCED FILES ABOUT FITS

def load_fit_result(path):
    """Read a fit_result.txt written by reporting.report() and return a plain
    dict that carries everything needed to reproduce the plots."""
    values, errors, fixed = {}, {}, {}
    chi2, ndf, fit_status = None, None, None

    with open(path, 'r') as infile:
        for raw in infile:
            line = raw.strip()

            ## - get the chi2, e.g. " Fit status   : 2    - Fit is valid but covariance not postive definite"
            if line.startswith("Fit status "):
                fit_status = int(line.split(":")[-1].strip().split("-")[0])
            ## - get the chi2, e.g. " chi2         : 71.82"
            if line.startswith("chi2  "):
                chi2 = float(line.split(":")[1].strip())
            ## get the ndf, e.g. "ndf          : 116   (N = 127, free params = 11)"
            elif line.startswith("ndf "):
                ndf = int(line.split(":")[1].split("(")[0].strip())

            ## - get the parameter results, two possibilities for free/fixed results:
            ## free:  "   g_0_ee         =   +0.3412  +/- 0.0231"
            ## fixed: "   M_0            =   +3.6861      ------"
            if "=" in line and not line.startswith("="):
                name, rest = line.split("=", 1)
                name = name.strip()
                rest = rest.strip()

                if "------" in rest: ## must be fixed: value is whatever comes before the dashes
                    val_str = rest.replace("------", "").strip()
                    values[name] = float(val_str)
                    errors[name] = None
                    fixed[name]  = True
                elif "+/-" in rest: ## must be free: there is a value and unc to split up
                    val_str, err_str = rest.split("+/-")
                    values[name] = float(val_str.strip())
                    errors[name] = float(err_str.strip())
                    fixed[name]  = False

    if not values:
        raise ValueError(
            f"\033[1;93;47m[LOAD ERROR]\033[0m No parameter lines found in {path}.\n"
            "             Check the file was written by reporting.report()."
        )
    if chi2 is None or ndf is None:
        raise ValueError(
            f"\033[1;93;47m[LOAD ERROR]\033[0m Could not parse chi2 / ndf from {path}."
        )

    print(f"\033[1;93;47m[LOAD INFO]\033[0m Read fit result from {path}")
    print(f"            chi2={chi2:.2f}  ndf={ndf}  fit_status={fit_status}")
    print(f"            {sum(not v for v in fixed.values())} free + {sum(fixed.values())} fixed parameters")

    return {
        "chi2"       : chi2,
        "ndf"        : ndf,
        "fit_status" : fit_status,
        "values"     : values,
        "errors"     : errors,
        "fixed"      : fixed,
    }


def load_fit_conditions(path):
    """Read a fit_conditions.txt file written by reporting.save_conditions()
    and return a dict that can be used to overwrite options in a config.
    """
    conditions = {}
    in_channels = False
    in_data = False
    channels = []
    resonances = []
    start_values = {}

    with open(path, 'r') as infile:
        for raw in infile:
            line = raw.strip()

            if line.startswith("-- channels --"): ## next loop will go through channels
                in_channels, in_data_fitted = True, False
                continue
            elif line.startswith("-- data fitted --"): ## next loop will go through the fitted data
                in_channels, in_data_fitted = False, True
                conditions.setdefault("fit", {})["fit_range"] = {}
                continue
            elif line.startswith("--") or line.startswith("="): ## end of either section
                in_channels, in_data_fitted = False, False
            elif in_channels and line:
                # format: "[0] ee           mass=0.000511  L=0  group=ee       (production)"
                line = line.split("]", 1)[1].strip()
                name, rest = line.split(None, 1)
                tokens = {}
                for token in rest.split():
                    if "=" in token:
                        k, v = token.split("=", 1)
                        tokens[k] = v
                    elif token.startswith("(") and token.endswith(")"):
                        tokens["role"] = token.strip("()")
                channels.append({
                    "name":           name,
                    "mass":           float(tokens["mass"]),
                    "oam":            int(tokens["L"]),
                    "coupling_group": tokens["group"].rstrip(","),
                })
                if "exc-mode" in tokens.keys():
                    channels[-1]["exclusive_name"] = tokens["exc-mode"].rstrip(",")
            elif in_data_fitted and line:
                # format: "inclusive    : 3.69 - 4.85"  or  "D0D0bar      : 3.55 - 4.85"
                name, value_part = (s.strip() for s in line.split(":", 1))
                lo_str, hi_str = value_part.split("|")[0].split(" - ")
                rng = {"low": float(lo_str), "high": float(hi_str)}
                if name == "inclusive":
                    conditions["fit"]["fit_range"]["inclusive"] = rng
                else:
                    conditions["fit"]["fit_range"].setdefault("exclusive", {})[name] = rng
            elif line.startswith("z0 value"):
                # format: "   z0 value (q0 value)       : 3.0 (0.3333)"
                value_part = line.split(":", 1)[1].strip()
                z0_val = value_part.split("(")[0].strip()
                conditions.setdefault("constants", {})["z0"] = int(z0_val)
            elif line.startswith("Number of resonances"):
                value_part = line.split(":", 1)[1].strip()
                n_val = int(value_part.split("(")[0].strip())
                conditions["resonances"] = n_val
            elif "start=" in line and "limits=" in line:
                # format (free params only, fixed ones have ------fixed------ instead of limits):
                # "   g_1_ee         start=  +0.3412   limits=( +0.000,  +2.000)"
                name = line.split()[0]
                start_values[name] = float(line.split("start=", 1)[1].split()[0])

    conditions["channels"] = channels
    conditions["start_values"] = start_values

    return conditions