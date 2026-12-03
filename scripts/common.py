#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared helpers for the spatialinfercnv_9p21_mtap_batch pipeline.

This module is intentionally dependency-light (PyYAML + stdlib) and contains no
dataset-specific constants so that every stage can be reused across cohorts.
"""
from __future__ import annotations

import os
import sys
import time
import json
import gzip
import copy
from pathlib import Path

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


# ----------------------------------------------------------------------------- config
def load_config(path):
    """Load a YAML config file into a plain dict."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to read config files")
    with open(path, "r") as fh:
        cfg = yaml.safe_load(fh) or {}
    return cfg


def cfg_get(cfg, dotted, default=None):
    """Fetch a nested config value using a dotted path, e.g. cfg_get(c, 'infercnv.cutoff')."""
    cur = cfg
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return default if cur is None else cur


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config_with_defaults(path, default_path=None):
    """Load user config, deep-merging on top of the bundled default config."""
    cfg = {}
    if default_path and os.path.exists(default_path):
        cfg = load_config(default_path)
    if path:
        cfg = _deep_merge(cfg, load_config(path))
    return cfg


# ----------------------------------------------------------------------------- tmp safety
def resolve_tmp_dir(tmp_dir, create=True):
    """Validate a scratch directory and export TMPDIR/TEMP/TMP for child code.

    The system scratch root (``/tmp`` and its subdirectories) is rejected so that
    heavy intermediate files never silently spill onto a small root filesystem.
    """
    if tmp_dir is None or str(tmp_dir).strip() == "":
        raise ValueError("--tmp-dir is required and may not be empty")
    real = Path(tmp_dir).expanduser().resolve()
    real_s = str(real)
    forbidden = [Path("/tmp").resolve()]
    for f in forbidden:
        fs = str(f)
        if real_s == fs or real_s.startswith(fs + os.sep):
            raise ValueError(
                "Refusing to use the system scratch directory '%s'; "
                "point --tmp-dir at a project-local scratch folder" % real_s
            )
    if create:
        real.mkdir(parents=True, exist_ok=True)
    for var in ("TMPDIR", "TEMP", "TMP"):
        os.environ[var] = real_s
    return real_s


def set_matplotlib_config(tmp_dir):
    mpl = Path(tmp_dir) / "mpl"
    mpl.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl)


# ----------------------------------------------------------------------------- logging
class Logger:
    """Timestamped console + optional file logger."""

    def __init__(self, name, log_path=None):
        self.name = name
        self.t0 = time.time()
        self.fh = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(log_path, "w")

    def __call__(self, msg, *args):
        if args:
            msg = msg % args
        line = "[%s | %7.1fs] %s" % (self.name, time.time() - self.t0, msg)
        print(line)
        sys.stdout.flush()
        if self.fh is not None:
            self.fh.write(line + "\n")
            self.fh.flush()

    def close(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None


# ----------------------------------------------------------------------------- misc
TRUE_WORDS = {"1", "true", "t", "yes", "y", "on"}


def as_bool(v, default=False):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in TRUE_WORDS


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(path)


def read_table(path):
    """Read a TSV/CSV by extension without pandas friction."""
    import pandas as pd
    sep = "\t" if str(path).endswith((".tsv", ".tab", ".txt")) else ","
    return pd.read_csv(path, sep=sep)


def read_gene_order(path):
    """Read a 4-column gene order table: gene, chr, start, end (no header)."""
    import pandas as pd
    df = pd.read_csv(path, sep="\t", header=None,
                     names=["gene", "chr", "start", "end"])
    df["gene"] = df["gene"].astype(str)
    df["chr"] = df["chr"].astype(str)
    df["start"] = df["start"].astype("int64")
    df["end"] = df["end"].astype("int64")
    return df


AUTOSOMES = ["chr%d" % i for i in range(1, 23)]
CHR_ORDER = {f"chr{i}": i for i in range(1, 23)}


def parse_gtf_genes(gtf_path, cache_path=None):
    """Parse a GTF/GFF and return gene_id, gene_name, chrom, start, end.

    Results are cached as a TSV so repeated batch runs do not re-scan the GTF.
    """
    import pandas as pd
    import re

    if cache_path and os.path.exists(cache_path):
        return pd.read_csv(cache_path, sep="\t")

    pat_id = re.compile(r'gene_id "([^"]+)"')
    pat_nm = re.compile(r'gene_name "([^"]+)"')
    rows = []
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "gene":
                continue
            mid = pat_id.search(f[8])
            if not mid:
                continue
            mn = pat_nm.search(f[8])
            rows.append((
                mid.group(1).split(".")[0],
                mn.group(1) if mn else "",
                f[0],
                int(f[3]),
                int(f[4]),
            ))
    df = pd.DataFrame(rows, columns=["gene_id", "gene_name", "chrom", "start", "end"])
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, sep="\t", index=False)
    return df


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)


def safe_float(x, default=float("nan")):
    try:
        v = float(x)
        return v
    except Exception:
        return default
