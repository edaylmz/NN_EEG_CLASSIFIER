import os, io, re, zipfile
import numpy as np

SET_MAP = {
    "A": "Z.zip",
    "B": "O.zip",
    "C": "N.zip",
    "D": "F.zip",
    "E": "S.zip",
}

def _read_signal_from_zip(zf: zipfile.ZipFile, member: str):
    with zf.open(member, "r") as f:
        data = np.loadtxt(io.TextIOWrapper(f, encoding="utf-8", errors="ignore"))
    data = np.asarray(data, dtype=np.float32).reshape(-1)
    if data.shape[0] > 4097:
        data = data[:4097]
    elif data.shape[0] < 4097:
        pad = 4097 - data.shape[0]
        data = np.pad(data, (0, pad), mode="constant")
    return data

def _collect_txt_members(zf: zipfile.ZipFile):
    names = []
    for n in zf.namelist():
        if n.endswith("/"):
            continue
        base = os.path.basename(n)
        if re.search(r"\.(txt)$", base, flags=re.IGNORECASE):
            names.append(n)
    names_sorted = sorted(names, key=lambda x: x.lower())
    return names_sorted

def load_bonn_dataset(bonn_root: str):
    out = {}
    for k, zipname in SET_MAP.items():
        zpath = os.path.join(bonn_root, zipname)
        if not os.path.isfile(zpath):
            raise FileNotFoundError(f"Missing zip for set {k}: {zpath}")
        with zipfile.ZipFile(zpath, "r") as zf:
            members = _collect_txt_members(zf)
            if len(members) == 0:
                raise RuntimeError(f"No .txt files found inside {zpath}")
            signals = [ _read_signal_from_zip(zf, m) for m in members ]
        arr = np.stack(signals, axis=0)
        out[k] = arr
    return out

CASES = {
    1: ["A","E"],
    2: ["B","E"],
    3: ["AB","E"],
    4: ["C","E"],
    5: ["D","E"],
    6: ["CD","E"],
    7: ["A","D"],
    8: ["ABCD","E"],
    9: ["AB","CDE"],
    10: ["A","C","E"],
    11: ["AB","CD","E"],
    12: ["A","B","C","D","E"],
}

def assemble_Xy_for_case(data_by_set, case_groups):
    Xs, ys, class_names = [], [], []
    for idx, grp in enumerate(case_groups):
        sets = list(grp)
        class_names.append(grp)
        cat = [ data_by_set[s] for s in sets ]
        mat = np.concatenate(cat, axis=0)
        Xs.append(mat)
        ys.append(np.full((mat.shape[0],), idx, dtype=np.int64))
    X = np.vstack(Xs).astype(np.float32)
    y = np.concatenate(ys, axis=0)
    return X, y, class_names

def make_case_splits_bonn(case_id: int):
    return CASES[case_id]
