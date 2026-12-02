"""Unit tests for the cost model, acceptance estimation and held-out analysis.

Run: python -m pytest tests/ -q
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import analysis_final as af  # noqa: E402
from cost_model import HardwareModel, expected_tokens_per_step  # noqa: E402


def test_expected_tokens_geometric():
    assert af.e_geom(0.5, 0) == 1.0
    assert af.e_geom(0.5, 1) == pytest.approx(1.5)
    assert af.e_geom(0.5, 3) == pytest.approx(1 + 0.5 + 0.25 + 0.125)
    assert expected_tokens_per_step(0.5, 3) == pytest.approx(1.875)


def test_invert_length_recovers_alpha():
    for alpha in (0.3, 0.6, 0.8):
        for g in (1, 2, 4):
            assert af.invert_len(af.e_geom(alpha, g), g) == pytest.approx(alpha, abs=1e-4)


def test_macro_step_grows_with_batch_and_gamma():
    hw = HardwareModel()
    assert hw.macro_step_seconds(64, 2) > hw.macro_step_seconds(1, 2)
    assert hw.macro_step_seconds(8, 4) > hw.macro_step_seconds(8, 1)


def _synthetic_rows(c0, c1, tm=0.014, tf=6e-5, alpha=0.65):
    """Throughput generated from roofline + a known constant overhead."""
    rows = []
    for split in "AB":
        for rep in range(2):
            for g in range(5):
                for B in (1, 2, 4, 8, 16, 32, 64):
                    E = af.e_geom(alpha, g)
                    step = tm + tf * B * (g + 1) + (c0 if g else 0) + c1 * g
                    rows.append({"gamma": g, "batch": B, "split": split, "rep": rep,
                                 "thr": B * E / step, "af": (E - 1) / g if g else 0.0,
                                 "al": E, "pp": []})
    return rows


def test_overhead_fit_recovers_known_terms():
    rows = _synthetic_rows(c0=0.006, c1=0.004)
    A = [r for r in rows if r["split"] == "A"]
    _, info = af.fit_policies(A, list(range(5)), [1, 2, 4, 8, 16, 32, 64], 0.014, 6e-5)
    assert info["overhead_c0_ms"] == pytest.approx(6.0, abs=0.05)
    assert info["overhead_c1_ms_per_tok"] == pytest.approx(4.0, abs=0.05)


def test_overhead_model_beats_roofline_when_overhead_exists():
    rows = _synthetic_rows(c0=0.006, c1=0.004)
    gammas, batches = list(range(5)), [1, 2, 4, 8, 16, 32, 64]
    A = [r for r in rows if r["split"] == "A"]
    pols, _ = af.fit_policies(A, gammas, batches, 0.014, 6e-5)
    T = af.agg(rows, "B")
    def worst(ch):
        return max((max(T[(g, B)][0] for g in gammas) - T[(ch[B], B)][0]) / max(T[(g, B)][0] for g in gammas)
                   for B in batches)
    assert worst(pols["abl: corrected + overhead"]) < 1e-9          # exact on noise-free data
    assert worst(pols["cm-corrected"]) > worst(pols["abl: corrected + overhead"])


def test_shipped_results_reproduce_headline():
    """Guards the report's headline numbers against silent analysis changes."""
    ev = af.evaluate("ngram", "A", "B")
    if ev is None:
        pytest.skip("results_final not present")
    assert ev["policies"]["cm-corrected"]["worst"] == pytest.approx(15.74, abs=0.01)
    assert ev["policies"]["abl: corrected + overhead"]["worst"] == pytest.approx(1.46, abs=0.01)
