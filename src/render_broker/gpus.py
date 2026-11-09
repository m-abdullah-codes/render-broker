"""Cycles speed of each GPU, so the planner can compare cost per unit of *work*, not per hour.

Scores: Blender Open Data, Blender 4.5.0, OptiX, median "samples per minute" score
(opendata.blender.org, read 2026-11-07). Override or add with RB_GPU_SCORES="RTX 5090=15000,RTX 4090=11000".

VRAM never makes Cycles faster; it is only a pass/fail gate. Data-center AI cards (H100/A100) lack
RT cores and are 2.5-4x slower than an RTX 5090 at several times the price.
"""
from __future__ import annotations

import re

from .config import env

REF_GPU = "RTX 5090"

# canonical name -> (OptiX score, VRAM GB, min CUDA driver version required by Blender for this arch)
GPUS: dict[str, tuple[float, int, float]] = {
    "RTX PRO 6000": (16737, 96, 12.8),
    "RTX PRO 6000 SERVER": (15519, 96, 12.8),
    "RTX PRO 6000 MAX-Q": (14746, 96, 12.8),
    "RTX 5090": (14966, 32, 12.8),
    "RTX 4090": (11061, 24, 11.8),
    "RTX PRO 5000": (10929, 48, 12.8),
    "RTX 6000 ADA": (10655, 48, 11.8),
    "L40": (9278, 48, 11.8),
    "RTX 5080": (9138, 16, 12.8),
    "L40S": (8600, 48, 11.8),
    "RTX PRO 4500": (8487, 32, 12.8),
    "RTX 4080 SUPER": (8419, 16, 11.8),
    "RTX 4080": (8388, 16, 11.8),
    "RTX 5070 TI": (7589, 16, 12.8),
    "RTX 4070 TI SUPER": (7116, 16, 11.8),
    "RTX PRO 4000": (6256, 24, 12.8),
    "RTX 5070": (6174, 12, 12.8),
    "H200": (6174, 141, 12.0),
    "H100": (5930, 80, 11.8),
    "RTX 5000 ADA": (5677, 32, 11.8),
    "RTX 3090 TI": (5553, 24, 11.1),
    "RTX 3090": (5412, 24, 11.1),
    "RTX A6000": (5145, 48, 11.1),
    "RTX 3080": (4529, 10, 11.1),
    "RTX 4000 ADA": (4446, 20, 11.8),
    "RTX A5000": (4390, 24, 11.1),
    "RTX 5060 TI": (4309, 16, 12.8),
    "A40": (4077, 48, 11.1),
    "RTX 4060 TI": (3941, 16, 11.8),
    "A100": (3679, 80, 11.1),
    "A10": (3485, 24, 11.1),
    "L4": (3447, 24, 11.8),
    "RTX A4000": (2956, 16, 11.1),
    "RTX 2000 ADA": (2659, 16, 11.8),
    "LOCAL": (700, 64, 0.0),  # the local simulator (CPU), for tests only
}


def _apply_overrides() -> None:
    raw = env("RB_GPU_SCORES")
    for part in filter(None, (p.strip() for p in raw.split(","))):
        if "=" in part:
            name, val = part.split("=", 1)
            key = canonical(name)
            old = GPUS.get(key, (0, 0, 0.0))
            GPUS[key] = (float(val), old[1], old[2])


_ALIASES = [
    (r"\bGEFORCE\b|\bNVIDIA\b|\bGENERATION\b|\bEDITION\b|\bBLACKWELL\b|\bPCIE\b|\bSXM\d?\b|\bHBM\d?E?\b|\bNVL\b", " "),
    (r"\(.*?\)", " "),
    (r"\b\d+\s?GB\b", " "),
    (r"-", " "),
    (r"\bRTX\s*(\d{4})S\s*TI\b", r"RTX \1 TI SUPER"),
    (r"\bRTX\s*(\d{4})\s*TI\s*S\b", r"RTX \1 TI SUPER"),
    (r"\bRTX\s*(\d{4})S\b", r"RTX \1 SUPER"),
    (r"\bRTX\s*(\d{4})\s*TI\b", r"RTX \1 TI"),
    (r"\b(\d{4})ADA\b", r"\1 ADA"),
    (r"\bA(\d{4})\s+ADA\b", r"\1 ADA"),
    (r"\bRTX PRO (\d{4}) (WS|WORKSTATION)\b", r"RTX PRO \1"),
    (r"\bRTX PRO (\d{4}) (S|SERVER)\b", r"RTX PRO \1 SERVER"),
    (r"\bRTX PRO (\d{4}) (MAXQ|MAX Q)( WORKSTATION)?\b", r"RTX PRO \1 MAX-Q"),
    (r"\bTESLA\b", " "),
]


def canonical(name: str) -> str:
    s = " " + (name or "").upper() + " "
    for pat, rep in _ALIASES:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("MAX Q", "MAX-Q")
    if s.startswith("RTX PRO 6000") and s not in GPUS:
        s = "RTX PRO 6000 SERVER" if "SERVER" in s else ("RTX PRO 6000 MAX-Q" if "MAX" in s else "RTX PRO 6000")
    for base in ("H100", "H200", "A100"):
        if s.startswith(base):
            return base
    if s in ("6000 ADA", "RTX6000 ADA"):
        return "RTX 6000 ADA"
    if re.fullmatch(r"(RTX )?A(4000|5000|6000)", s):
        return "RTX A" + s[-4:]
    if re.fullmatch(r"\d{4} ADA", s):
        return "RTX " + s
    return s


def score(name: str) -> float:
    return GPUS.get(canonical(name), (0, 0, 0.0))[0]


# CUDA backend (no RT cores) relative to OptiX on the same card. Blender Open Data 4.4/4.5 medians,
# read 2026-11-09; other cards use the average. Salad's containers cannot load OptiX (error 7804).
CUDA_FACTOR_DEFAULT = 0.67
CUDA_FACTOR = {"RTX 5090": 0.66, "RTX 4090": 0.73, "RTX 4080 SUPER": 0.68, "RTX 3090": 0.70,
               "RTX 4060 TI": 0.62, "RTX PRO 6000 SERVER": 0.60, "A10": 0.72}


def speed(name: str, backend: str = "optix") -> float:
    """Speed relative to an RTX 5090 running OptiX (1.0). backend: optix | cuda | cpu."""
    s = score(name) / GPUS[REF_GPU][0]
    if backend == "cuda":
        s *= CUDA_FACTOR.get(canonical(name), CUDA_FACTOR_DEFAULT)
    return s


def known(name: str) -> bool:
    return canonical(name) in GPUS


def min_cuda(name: str) -> float:
    return GPUS.get(canonical(name), (0, 0, 12.8))[2]


_apply_overrides()
