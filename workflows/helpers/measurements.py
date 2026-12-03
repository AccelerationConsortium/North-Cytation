"""Plate-reader measurements from robot_state/measurements.yaml.

A workflow names the kinds of read it wants (READS: intensity, fluorescence_spectrum,
turbidity, ...); this turns each into a protocol file for each dye and plate size.
A READS item can also be a protocol entry's own name, to pin one version.
"""
from functools import lru_cache
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / "robot_state" / "measurements.yaml"
SPECTRUM_KINDS = ("fluorescence_spectrum", "absorbance_spectrum")
_PLATE_SIZE = {"96 WELL PLATE": 96, "48 WELL PLATE": 48, "24 WELL PLATE": 24}


@lru_cache(maxsize=None)
def table(path=FILE):
    import yaml
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for name, p in data["protocols"].items():
        if p.get("scope") not in ("dye", "plate"):
            raise ValueError(f"{Path(path).name}: protocol {name} needs scope dye or plate")
    for dye, d in data["dyes"].items():
        for kind, name in d["reads"].items():
            if name not in data["protocols"]:
                raise ValueError(f"{Path(path).name}: dye {dye} {kind} names unknown protocol {name}")
    return data


def dyes():
    return sorted(table()["dyes"])


def dye(name):
    """The dye's entry (reads, metric, epsilon)."""
    if name not in table()["dyes"]:
        raise ValueError(f"Unknown dye {name!r}; known: {', '.join(dyes())}")
    return table()["dyes"][name]


def protocol(name):
    if name not in table()["protocols"]:
        raise ValueError(f"Unknown protocol {name!r} in {FILE.name}")
    return dict(table()["protocols"][name], name=name)


def resolve(read, dye_name=None):
    """A READS item -> protocol entry: a kind looked up for the dye, or a protocol name
    (e.g. turbidity, or a pinned version). None if the dye has no read of that kind."""
    if read in table()["protocols"]:
        return protocol(read)
    if dye_name is None:
        raise ValueError(f"{read!r} is not a protocol in {FILE.name}")
    name = dye(dye_name)["reads"].get(read)
    return protocol(name) if name else None


def path(p, plate_type):
    """Full protocol file path for a plate type; error if the file does not exist for that size."""
    size = _PLATE_SIZE.get(plate_type)
    if size not in p["plates"]:
        raise ValueError(f"Protocol {p['name']} ({p['file']}) has no {plate_type} version "
                         f"(sizes: {', '.join(map(str, p['plates']))})")
    return str(Path(table()["folder"]) / p["file"].format(plate=size))


def image_folder():
    """Folder Gen5 saves imaging-read TIFFs in (image_folder); error if not set."""
    folder = table().get("image_folder")
    if not folder:
        raise ValueError(f"image_folder is not set in {FILE.name}")
    return Path(folder)


def metric_column(dye_name):
    """Results column the CMC fit uses: fluorescence_<first channel>, or "ratio"."""
    d = dye(dye_name)
    if d["metric"] == "ratio":
        return "ratio"
    return f"fluorescence_{protocol(d['reads']['intensity'])['channels'][0]}"


def cmc_direction(dye_name):
    """"up" or "down": how the dye's metric moves above the CMC (dyes.<name>.cmc_direction)."""
    direction = dye(dye_name).get("cmc_direction")
    if direction not in ("up", "down"):
        raise ValueError(f"Dye {dye_name!r} needs cmc_direction up or down in {FILE.name}")
    return direction


def ratio_columns(dye_name):
    """(first, second) intensity columns for a ratio dye, else None."""
    d = dye(dye_name)
    if d["metric"] != "ratio":
        return None
    first, second = protocol(d["reads"]["intensity"])["channels"][:2]
    return f"fluorescence_{first}", f"fluorescence_{second}"


def absorbance(dye_name):
    """(absorbance column, epsilon per M cm) for the analysis, or (None, None)."""
    d = dye(dye_name)
    eps = d.get("epsilon")
    if not eps:
        return None, None
    return f"absorbance_{eps['nm']}", float(eps["per_M_cm"])
