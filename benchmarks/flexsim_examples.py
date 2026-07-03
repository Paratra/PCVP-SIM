"""
benchmarks/flexsim_examples.py

Loader for FlexSIM's Examples/ folder (Soubies et al., J. Microscopy 2024).

FlexSIM ships 20 open 2D-SIM datasets in its GitHub repo
(https://github.com/esoubies/FlexSIM) under Examples/.  Each subfolder is named
"Reference_SIM-type_Bio-structure" and contains a MATLAB script that

  (1) downloads the raw data from a URL,
  (2) sets FlexSIM reconstruction parameters (pixel size, NA, lambda, # phases,
      # orientations, acquisition convention),
  (3) calls FlexSIM.m.

This loader scans those scripts, parses the parameters, and exposes a uniform
Python API so we can run the same datasets through VP / VP-Robust / etc. using
the *exact* parameter values that FlexSIM used in their paper.  No port-fidelity
ambiguity: the data are the data, and the parameters are whatever FlexSIM set.

Usage:
    # 1. Clone FlexSIM once (anywhere -- set FLEXSIM_ROOT if non-default):
    #    git clone https://github.com/esoubies/FlexSIM ../FlexSIM
    #
    # 2. List what was found:
    python -m benchmarks.flexsim_examples
    #
    # 3. Download all raw data (cached under runs/flexsim_cache/):
    python -m benchmarks.flexsim_examples --fetch
    #
    # 4. In code:
    from benchmarks.flexsim_examples import discover_datasets, load_stack
    for ds in discover_datasets():
        stack, meta = load_stack(ds)
        # ... run baselines on (stack, meta) ...
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Configuration: where FlexSIM is cloned, where to cache downloads
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
_VP_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))

def _auto_detect_flexsim_root() -> str:
    """Pick the first plausible FlexSIM checkout on disk."""
    cand = [
        os.environ.get("FLEXSIM_ROOT"),
        os.path.join(_VP_ROOT, "third_party", "FlexSIM-main"),
        os.path.join(_VP_ROOT, "third_party", "FlexSIM"),
        os.path.join(_VP_ROOT, os.pardir, "FlexSIM-main"),
        os.path.join(_VP_ROOT, os.pardir, "FlexSIM"),
    ]
    for c in cand:
        if c and os.path.isdir(c):
            return os.path.abspath(c)
    return os.path.abspath(os.path.join(_VP_ROOT, os.pardir, "FlexSIM"))


_DEFAULT_FLEXSIM_ROOT = _auto_detect_flexsim_root()
_DEFAULT_CACHE_DIR = os.environ.get(
    "FLEXSIM_CACHE",
    os.path.abspath(os.path.join(_VP_ROOT, "runs", "flexsim_cache")),
)


# ---------------------------------------------------------------------------
# Dataset config dataclass
# ---------------------------------------------------------------------------

@dataclass
class FlexSIMDataset:
    """One dataset entry parsed from FlexSIM's Examples/ folder."""
    id: str                                   # subfolder name
    reference: str = ""                       # first "_"-split field
    sim_type: str = ""                        # second "_"-split field (TIRF-SIM etc.)
    bio_structure: str = ""                   # rest of folder name

    script_path: str = ""                     # absolute path to the .m file
    data_url: Optional[str] = None
    data_filename: Optional[str] = None

    # Optical / acquisition parameters
    pixel_size_um: Optional[float] = None     # params.res
    na: Optional[float] = None                # params.Na
    wavelength_em_um: Optional[float] = None  # params.lamb (emission)
    n_orientations: Optional[int] = None      # params.nbOr
    n_phases: Optional[int] = None            # params.nbPh
    acq_convention: Optional[str] = None      # params.AcqConv, 'pa' or 'ap'

    # Anything else we stumble on (e.g. params.roi)
    extra_params: Dict[str, str] = field(default_factory=dict)

    # Original MATLAB text (for debugging / manual fixes)
    raw_matlab_text: str = ""

    # -- helpers --
    def is_downloadable(self) -> bool:
        return bool(self.data_url)

    def archive_type(self) -> Optional[str]:
        """If data_url points to an archive that needs extraction, return its
        type ('rar', '7z', 'zip'); else None (direct .tif / .mat download).

        Detection priority:
          1. Explicit ``archive_type`` parsed from ``extra_params`` (MATLAB
             unrar/7z/unzip call).
          2. URL extension or URL substring.
        """
        at = (self.extra_params or {}).get("archive_type")
        if at:
            return at
        if not self.data_url:
            return None
        url = self.data_url.lower()
        url_path = url.split("?")[0]
        for ext in (".rar", ".7z", ".zip"):
            if url_path.endswith(ext):
                return ext.lstrip(".")
        if ".rar" in url: return "rar"
        if ".7z"  in url: return "7z"
        return None

    def is_directly_loadable(self) -> bool:
        """True if data_url is a direct .tif/.tiff/.mat we can load without
        extracting a nested archive."""
        if not self.data_url:
            return False
        return self.archive_type() is None

    def is_complete(self) -> bool:
        """True if we have enough params to actually run an estimator."""
        return all(v is not None for v in (
            self.pixel_size_um, self.na, self.wavelength_em_um,
            self.n_orientations, self.n_phases,
        ))

    def missing_fields(self) -> List[str]:
        out = []
        for k in ("pixel_size_um", "na", "wavelength_em_um",
                  "n_orientations", "n_phases"):
            if getattr(self, k) is None:
                out.append(k)
        return out

    def to_meta(self, H: int, W: int,
                default_na: float = 1.2,
                default_lam_um: float = 0.525,
                default_dx_um: float = 0.065) -> Dict:
        """Build the meta dict that vpsim.build_pupil / our baselines expect.

        SI units: dx and lambda in metres.
        """
        na = float(self.na if self.na is not None else default_na)
        lam_em_m = float((self.wavelength_em_um if self.wavelength_em_um is not None
                          else default_lam_um) * 1e-6)
        dx_m = float((self.pixel_size_um if self.pixel_size_um is not None
                      else default_dx_um) * 1e-6)
        return {
            "H": int(H), "W": int(W), "dx": dx_m,
            "NA_det": na, "NA_illum": na,
            "lambda_em": lam_em_m, "lambda_ex": lam_em_m,
            "n_angles": int(self.n_orientations or 3),
            "n_phases": int(self.n_phases or 3),
            "zernike_coeffs": {},
            "thetas_rad": None,
            "source": "flexsim_examples",
            "flexsim_id": self.id,
            "acq_convention": (self.acq_convention or "pa").lower(),
        }


# ---------------------------------------------------------------------------
# MATLAB script parsing
# ---------------------------------------------------------------------------

# Match a floating-point literal, e.g. 0.525, 525e-3, 1.49
_RE_FLOAT = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

# FlexSIM's MATLAB scripts use these assignments -- we match both "params.X = ..."
# and bare "X = ..." forms (some scripts use a local struct, some don't).
_RE_MAP = {
    "pixel_size_um":    [
        re.compile(rf"\bparams\.res\s*=\s*({_RE_FLOAT})"),
        re.compile(rf"\bres\s*=\s*({_RE_FLOAT})\s*;"),
    ],
    "na":               [
        re.compile(rf"\bparams\.Na\s*=\s*({_RE_FLOAT})"),
        re.compile(rf"\bNa\s*=\s*({_RE_FLOAT})\s*;"),
    ],
    "wavelength_em_um": [
        re.compile(rf"\bparams\.lamb\s*=\s*({_RE_FLOAT})"),
        re.compile(rf"\blamb\s*=\s*({_RE_FLOAT})\s*;"),
        re.compile(rf"\bparams\.lambda\s*=\s*({_RE_FLOAT})"),
    ],
    "n_orientations":   [
        re.compile(rf"\bparams\.nbOr\s*=\s*(\d+)"),
        re.compile(rf"\bnbOr\s*=\s*(\d+)\s*;"),
    ],
    "n_phases":         [
        re.compile(rf"\bparams\.nbPh\s*=\s*(\d+)"),
        re.compile(rf"\bnbPh\s*=\s*(\d+)\s*;"),
    ],
    "acq_convention":   [
        re.compile(r"\bparams\.AcqConv\s*=\s*['\"](\w+)['\"]"),
        re.compile(r"\bparams\.StackOrder\s*=\s*['\"](\w+)['\"]"),
        re.compile(r"\bAcqConv\s*=\s*['\"](\w+)['\"]"),
        re.compile(r"\bStackOrder\s*=\s*['\"](\w+)['\"]"),
    ],
}

# Extract the local filename from e.g. fullfile(pwd,'xxx.tif') so we can rename
# the downloaded file on disk accordingly.
_RE_DATAPATH_FULLFILE = re.compile(
    r"\bparams\.DataPath\s*=\s*fullfile\s*\([^,]+,\s*['\"]([^'\"]+)['\"]"
)
_RE_DATAPATH_STRING = re.compile(
    r"\bparams\.DataPath\s*=\s*['\"]([^'\"]+)['\"]"
)

# Download-URL patterns (FlexSIM uses websave or a plain URL string).
# The first arg to websave may be a string literal ('xxx.tif') OR a MATLAB
# bracketed concat ([pwd,'/tmp'] or [pwd,'/tmp.rar']).  We grab the URL from
# the second arg either way.
_RE_WEBSAVE = re.compile(
    r"websave\s*\(\s*(\[[^\]]*\]|['\"][^'\"]+['\"])\s*,\s*['\"]([^'\"]+)['\"]"
)
_RE_URL_ASSIGN = re.compile(
    r"(?:\b[Uu][Rr][Ll])\s*=\s*['\"](https?://[^'\"]+)['\"]"
)
_RE_HTTP_LITERAL = re.compile(r"['\"](https?://[^'\"]+\.(?:tif|tiff|zip|mat))['\"]")


def _first_match(text: str, patterns) -> Optional[str]:
    for rx in patterns:
        m = rx.search(text)
        if m:
            return m.group(1)
    return None


def parse_matlab_script(text: str) -> Dict:
    """Extract the FlexSIM params we care about from an example .m file.

    Returns a dict of stringified values; caller casts to float/int.
    Unmatched keys are simply absent from the dict.
    """
    out: Dict[str, str] = {}
    for key, patterns in _RE_MAP.items():
        v = _first_match(text, patterns)
        if v is not None:
            out[key] = v

    # URL handling -- try websave first, then any URL assignment, then any HTTP literal.
    mws = _RE_WEBSAVE.search(text)
    if mws:
        first_arg = mws.group(1).strip()
        # String-literal form: 'xxx.tif' -> lift the filename
        if first_arg.startswith(("'", '"')):
            lit = first_arg[1:-1]
            if "/" in lit or "\\" in lit or lit.lower().endswith(
                    (".tif", ".tiff", ".zip", ".mat", ".rar", ".7z")):
                out["data_filename"] = os.path.basename(lit)
        out["data_url"] = mws.group(2)
    else:
        mu = _RE_URL_ASSIGN.search(text)
        if mu:
            out["data_url"] = mu.group(1)
        else:
            mh = _RE_HTTP_LITERAL.search(text)
            if mh:
                out["data_url"] = mh.group(1)

    # If DataPath used fullfile(pwd,'name.tif'), grab the filename from there.
    if "data_filename" not in out:
        mdp = _RE_DATAPATH_FULLFILE.search(text) or _RE_DATAPATH_STRING.search(text)
        if mdp:
            out["data_filename"] = os.path.basename(mdp.group(1))

    # Look for archive-extraction commands in the MATLAB script.  If the script
    # calls !unrar / !7z / unzip / untar after websave, the download is an
    # archive bundle and the user must extract manually (we don't ship an
    # unrar/7z binary).
    for kw, atype in (("unrar", "rar"), (" 7z", "7z"), ("unzip", "zip"),
                      ("untar", "tar")):
        if kw in text.lower():
            out.setdefault("archive_type", atype)
            break

    # Normalize units: FlexSIM puts res (pixel size) and lamb (wavelength) in NANOMETERS.
    # Convert to micrometers if the raw value is clearly nm-scale (> 10).
    for key in ("pixel_size_um", "wavelength_em_um"):
        if key in out:
            try:
                v = float(out[key])
                if v > 10.0:  # 680 nm -> 0.680 um; 0.525 um left alone
                    out[key] = str(v * 1e-3)
            except ValueError:
                pass
    return out


def _split_folder_name(folder: str) -> Tuple[str, str, str]:
    """Parse FlexSIM's example folder naming.

    The real repo uses ``<dataset-number>_<SIMtype>_<Biostructure>`` (e.g.
    "1_SLM_Tetraspeck", "4_Stand_Microtubules").  Return
    (reference, sim_type, bio_structure) where reference is the leading token
    (which may just be the dataset number).
    """
    parts = folder.split("_", 2)
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return parts[0], parts[1], ""
    return folder, "", ""


def _find_m_scripts_recursive(root: str, max_depth: int = 2) -> List[Tuple[str, str]]:
    """Walk ``root`` and return (rel_id, abs_script_path) pairs.

    A ``rel_id`` is the folder path relative to ``root`` with os-seps replaced
    by '__' -- this lets us handle nested channel subfolders like
    ``6_SLM_3Channels_1/Actin``.
    """
    out: List[Tuple[str, str]] = []
    root = os.path.abspath(root)
    for here, dirs, files in os.walk(root):
        m_scripts = sorted(f for f in files if f.endswith(".m"))
        if not m_scripts:
            continue
        rel = os.path.relpath(here, root)
        if rel == ".":
            continue  # don't pick up a script at the Examples/ root
        depth = rel.count(os.sep) + 1
        if depth > max_depth:
            continue
        main = [s for s in m_scripts if "main" in s.lower() or "recon" in s.lower()]
        script = main[0] if main else m_scripts[0]
        rel_id = rel.replace(os.sep, "__")
        out.append((rel_id, os.path.join(here, script)))
    return sorted(out)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def _find_examples_root(flexsim_root: str) -> Optional[str]:
    """FlexSIM's example folder has moved between "Examples" and "Data" across
    releases.  Try both."""
    for name in ("Examples", "Data"):
        cand = os.path.join(flexsim_root, name)
        if os.path.isdir(cand):
            return cand
    return None


def discover_datasets(flexsim_root: Optional[str] = None,
                      strict: bool = False) -> List[FlexSIMDataset]:
    """Scan FlexSIM's Examples/ (or Data/) folder.

    Returns one FlexSIMDataset per subfolder containing a .m script.
    If strict=True, drops datasets whose scripts we could not parse enough from.
    """
    root = flexsim_root or _DEFAULT_FLEXSIM_ROOT
    examples = _find_examples_root(root)
    if examples is None:
        raise FileNotFoundError(
            "Could not find 'Examples/' or 'Data/' folder in FlexSIM root "
            f"{root!r}.\n\nClone FlexSIM with:\n"
            "    git clone https://github.com/esoubies/FlexSIM\n"
            "and set the FLEXSIM_ROOT env var, e.g. "
            "export FLEXSIM_ROOT=/path/to/FlexSIM"
        )

    datasets: List[FlexSIMDataset] = []
    for rel_id, script_path in _find_m_scripts_recursive(examples, max_depth=2):
        try:
            with open(script_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue

        parsed = parse_matlab_script(text)
        # For nested channel folders use the top-level folder for classification.
        top_folder = rel_id.split("__", 1)[0]
        ref, sim_type, bio = _split_folder_name(top_folder)
        if "__" in rel_id:
            bio = (bio + "/" + rel_id.split("__", 1)[1]) if bio else rel_id.split("__", 1)[1]
        entry = rel_id

        def _f(k):
            v = parsed.get(k);  return float(v) if v is not None else None

        def _i(k):
            v = parsed.get(k);  return int(v) if v is not None else None

        extra = {}
        if parsed.get("archive_type"):
            extra["archive_type"] = parsed["archive_type"]

        ds = FlexSIMDataset(
            id=entry,
            reference=ref, sim_type=sim_type, bio_structure=bio,
            script_path=script_path,
            data_url=parsed.get("data_url"),
            data_filename=parsed.get("data_filename"),
            pixel_size_um=_f("pixel_size_um"),
            na=_f("na"),
            wavelength_em_um=_f("wavelength_em_um"),
            n_orientations=_i("n_orientations"),
            n_phases=_i("n_phases"),
            acq_convention=parsed.get("acq_convention"),
            extra_params=extra,
            raw_matlab_text=text,
        )
        if strict and not ds.is_complete():
            continue
        datasets.append(ds)
    return datasets


# ---------------------------------------------------------------------------
# Download + cache
# ---------------------------------------------------------------------------

def fetch_dataset(ds: FlexSIMDataset,
                  cache_dir: Optional[str] = None,
                  force: bool = False) -> str:
    """Locate raw data for ``ds``.  Order of preference:

    1. Cached copy under ``cache_dir/<ds.id>/<filename>``.
    2. A copy sitting next to the .m script (where MATLAB auto-downloads).
    3. Download from ``ds.data_url`` (fails in sandboxed environments).

    Returns the absolute local path.
    """
    cache = cache_dir or _DEFAULT_CACHE_DIR
    os.makedirs(cache, exist_ok=True)

    url = ds.data_url
    fname = ds.data_filename or (
        os.path.basename(url.split("?")[0]) if url else None) or (
        (hashlib.md5((url or ds.id).encode()).hexdigest()[:10] + ".bin"))
    dst_dir = os.path.join(cache, ds.id)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, fname)

    # (1) cache hit
    if os.path.exists(dst) and not force:
        return dst

    # (2) next to the .m script (MATLAB drops it there on first run)
    script_dir = os.path.dirname(ds.script_path) if ds.script_path else None
    if script_dir and os.path.isdir(script_dir):
        # try exact filename match first
        local = os.path.join(script_dir, fname)
        if os.path.isfile(local):
            return local
        # fall back: any .tif / .tiff / .mat that's not tmp*
        for f in os.listdir(script_dir):
            if (f.lower().endswith((".tif", ".tiff", ".mat"))
                    and not f.lower().startswith("tmp")):
                return os.path.join(script_dir, f)

    # (3) direct download
    if not url:
        raise FileNotFoundError(
            f"No cached file at {dst!r} and no URL to download for {ds.id!r}. "
            f"Run the MATLAB example script once, or drop the file manually.")

    print(f"[flexsim fetch] {ds.id}  <-  {url}", flush=True)
    tmp = dst + ".part"
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    return dst


# ---------------------------------------------------------------------------
# Load stack into VP-pipeline format
# ---------------------------------------------------------------------------

def _load_raw_array(path: str) -> np.ndarray:
    """Read a TIFF / MAT stack into a numpy array.

    Prefer ``tifffile`` (best multipage support), fall back to ``imageio``.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        try:
            import tifffile
            return tifffile.imread(path)
        except ImportError:
            pass
        try:
            import imageio.v3 as iio
            return np.asarray(iio.imread(path))
        except Exception as e:
            raise ImportError(
                "Either tifffile or imageio is required.  Install:  "
                "pip install tifffile  (preferred) or  pip install imageio"
            ) from e
    if ext == ".mat":
        # Fall back to scipy.io.loadmat; return the largest numeric array.
        from scipy.io import loadmat
        m = loadmat(path)
        arrs = [v for k, v in m.items() if isinstance(v, np.ndarray)
                and v.dtype.kind in "fiu" and v.ndim >= 2]
        if not arrs:
            raise ValueError(f"No numeric array found in {path}")
        return max(arrs, key=lambda a: a.size)
    raise ValueError(f"Unsupported extension: {ext} (only .tif/.tiff/.mat)")


def _reshape_to_apHW(arr: np.ndarray, n_or: int, n_ph: int,
                     acq_conv: str = "pa", id_hint: str = "") -> np.ndarray:
    """Reshape a (frames, H, W) stack into (n_or, n_ph, H, W).

    acq_conv:
        'pa' -> phase is the fast axis (default for FlexSIM TIRF-SIM)
        'ap' -> angle is the fast axis
    """
    if arr.ndim == 4 and arr.shape[0] == n_or and arr.shape[1] == n_ph:
        return arr
    if arr.ndim != 3:
        # Try to squeeze a leading singleton etc.
        arr = np.squeeze(arr)
        if arr.ndim != 3:
            raise ValueError(f"{id_hint}: expected 3D stack, got shape {arr.shape}")

    # Put the frame axis first (heuristic: frame axis is the one whose size
    # equals n_or*n_ph or, failing that, the smallest axis).
    n_exp = n_or * n_ph
    if arr.shape[0] == n_exp:
        pass
    elif arr.shape[-1] == n_exp:
        arr = np.moveaxis(arr, -1, 0)
    else:
        fa = int(np.argmin(arr.shape))
        if arr.shape[fa] != n_exp:
            warnings.warn(
                f"{id_hint}: stack has {arr.shape[fa]} frames on the shortest "
                f"axis but expected {n_or}x{n_ph}={n_exp}; "
                "proceeding anyway -- reshape may be wrong."
            )
        arr = np.moveaxis(arr, fa, 0)

    H, W = arr.shape[-2], arr.shape[-1]
    conv = (acq_conv or "pa").lower()
    if conv == "pa":
        out = arr.reshape(n_or, n_ph, H, W)
    elif conv == "ap":
        out = arr.reshape(n_ph, n_or, H, W).swapaxes(0, 1)
    else:
        warnings.warn(f"{id_hint}: unknown AcqConv {acq_conv!r}; defaulting to 'pa'")
        out = arr.reshape(n_or, n_ph, H, W)
    return out


def load_stack(ds: FlexSIMDataset,
               cache_dir: Optional[str] = None,
               ) -> Tuple[np.ndarray, Dict]:
    """Fetch (if needed) and load the raw SIM stack for ``ds``.

    Returns:
        stack : np.ndarray, shape (n_orientations, n_phases, H, W), float64
        meta  : dict, compatible with vpsim.build_pupil / our baselines
                (H, W, dx, NA_det, NA_illum, lambda_em, lambda_ex,
                 n_angles, n_phases, acq_convention, source, flexsim_id, ...)
    """
    path = fetch_dataset(ds, cache_dir=cache_dir)
    raw = _load_raw_array(path).astype(np.float64)

    n_or = int(ds.n_orientations or 3)
    n_ph = int(ds.n_phases or 3)
    stack = _reshape_to_apHW(raw, n_or, n_ph,
                             acq_conv=ds.acq_convention or "pa",
                             id_hint=ds.id)
    H, W = stack.shape[-2], stack.shape[-1]
    meta = ds.to_meta(H, W)
    return stack, meta


# ---------------------------------------------------------------------------
# Registry export (for running outside of a FlexSIM checkout)
# ---------------------------------------------------------------------------

def export_registry(datasets: List[FlexSIMDataset], out_path: str) -> None:
    """Dump a compact JSON listing of datasets (without raw_matlab_text)."""
    rec = []
    for ds in datasets:
        d = asdict(ds)
        d.pop("raw_matlab_text", None)
        rec.append(d)
    with open(out_path, "w") as f:
        json.dump({"n": len(rec), "datasets": rec}, f, indent=2)


def load_registry(path: str) -> List[FlexSIMDataset]:
    """Load a registry JSON produced by export_registry() -- useful for sharing."""
    with open(path) as f:
        obj = json.load(f)
    return [FlexSIMDataset(**d) for d in obj["datasets"]]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_table(datasets: List[FlexSIMDataset]) -> None:
    hdr = (f"{'ID':<44s} {'nOr':>3s} {'nPh':>3s} {'NA':>5s} "
           f"{'dx(um)':>7s} {'lam(um)':>8s} {'conv':>5s} {'URL'}")
    print(hdr)
    print("-" * len(hdr))
    for ds in datasets:
        url = ds.data_url or "(no URL)"
        url_disp = url if len(url) <= 60 else url[:57] + "..."
        print(f"{ds.id:<44s} "
              f"{('%d' % ds.n_orientations) if ds.n_orientations else '-':>3s} "
              f"{('%d' % ds.n_phases)       if ds.n_phases       else '-':>3s} "
              f"{('%.2f' % ds.na)           if ds.na           is not None else '-':>5s} "
              f"{('%.3f' % ds.pixel_size_um)    if ds.pixel_size_um    is not None else '-':>7s} "
              f"{('%.3f' % ds.wavelength_em_um) if ds.wavelength_em_um is not None else '-':>8s} "
              f"{(ds.acq_convention or '-'):>5s} "
              f"{url_disp}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description="FlexSIM Examples/ scanner + loader")
    ap.add_argument("--flexsim-root", default=None,
                    help="Path to cloned FlexSIM repo (default $FLEXSIM_ROOT or sibling dir)")
    ap.add_argument("--cache-dir", default=None,
                    help="Where to cache downloaded raw data (default runs/flexsim_cache)")
    ap.add_argument("--fetch", action="store_true",
                    help="Download raw data for every discovered dataset")
    ap.add_argument("--fetch-only", default=None,
                    help="Only fetch datasets whose id contains this substring")
    ap.add_argument("--strict", action="store_true",
                    help="Hide datasets whose scripts were not fully parsed")
    ap.add_argument("--export", default=None,
                    help="Write a compact JSON registry to this path")
    ap.add_argument("--dump-unparsed", action="store_true",
                    help="For each dataset, list which fields could not be parsed")
    ap.add_argument("--direct-only", action="store_true",
                    help="Restrict to datasets with direct .tif URLs (skip archives)")
    args = ap.parse_args()

    try:
        datasets = discover_datasets(args.flexsim_root, strict=args.strict)
    except FileNotFoundError as e:
        print(str(e))
        raise SystemExit(2)

    if args.direct_only:
        datasets = [d for d in datasets if d.is_directly_loadable()]

    print(f"Discovered {len(datasets)} dataset(s) in FlexSIM Examples/.\n")
    _print_table(datasets)

    if args.dump_unparsed:
        print("\nMissing fields per dataset:")
        for ds in datasets:
            miss = ds.missing_fields()
            if miss:
                print(f"  {ds.id}: missing {miss}")

    if args.export:
        export_registry(datasets, args.export)
        print(f"\nRegistry written to {args.export}")

    if args.fetch or args.fetch_only:
        print("\nFetching raw data...")
        for ds in datasets:
            if args.fetch_only and args.fetch_only.lower() not in ds.id.lower():
                continue
            if not ds.is_downloadable() and not ds.script_path:
                print(f"  [skip] {ds.id}: no URL and no script path")
                continue
            try:
                path = fetch_dataset(ds, cache_dir=args.cache_dir)
                sz = os.path.getsize(path) / 1e6
                print(f"  [ok]   {ds.id}  -> {path}  ({sz:.1f} MB)")
            except Exception as e:
                print(f"  [err]  {ds.id}: {e}")


if __name__ == "__main__":
    main()
