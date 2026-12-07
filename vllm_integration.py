"""
vllm_integration.py
--------------------
How the AdaptiveController connects to a REAL vLLM speculative-decode run.

This replaces the earlier 0.6.x-V0 sketch (`num_lookahead_slots` /
`SpecDecodeWorker`), which no longer exists: vLLM removed the V0 engine in
0.11.0, and the V1 spec-decode path is organized completely differently. The
integration we actually use on PSC (V100, vLLM 0.11.0, n-gram spec decode) has
two tiers, both reusing `controller.py` unchanged.

-----------------------------------------------------------------------------
TIER 1 -- controller-driven batch->gamma schedule (implemented, measured)
-----------------------------------------------------------------------------
vLLM 0.11.0 fixes `num_speculative_tokens` at engine-construction time, so the
realizable "adaptive" policy is a schedule that maps the running batch size to
a speculation length. The schedule is produced by the SAME objective the
simulator's AdaptiveController maximizes -- expected accepted tokens per unit
of GPU time under the calibrated cost model -- and the acceptance it is fed is
the real per-step acceptance FRACTION measured from vLLM's spec-decode metrics
(`vllm:spec_decode_num_accepted_tokens / num_draft_tokens`), exactly the float
contract in `controller.AdaptiveController.observe`.

This is what `hw/step4_grid.py` (measure the gamma x batch grid, reading the
acceptance fraction) and `hw/step5_policies.py` (choose gamma per batch with
the controller objective) implement end to end. The function below is the
shared decision rule; step5 applies it per batch.
-----------------------------------------------------------------------------
TIER 2 -- true per-step online gamma (stretch; GPU-only, not yet landed)
-----------------------------------------------------------------------------
To change gamma live inside one running engine, patch the V1 n-gram proposer
(`vllm.v1.spec_decode.ngram_proposer.NgramProposer`) so the number of proposed
tokens is `AdaptiveController.choose_gamma(running_batch, step)` each step, and
feed the rejection sampler's accepted counts back via `observe(fraction, g)`.
The mixin below marks those two hook points. This needs a vLLM source patch and
can only be validated on the GPU, so it is kept separate from the Tier-1 path
that produced the reported numbers.
"""

from __future__ import annotations

from cost_model import HardwareModel, expected_tokens_per_step
from controller import AdaptiveController


# ---------------------------------------------------------------------------
# TIER 1: the decision rule (reused by hw/step5_policies.py).
# ---------------------------------------------------------------------------
def controller_gamma_for_batch(hw: HardwareModel, batch: int, alpha_hat: float,
                               candidate_gammas) -> int:
    """
    The AdaptiveController objective, restricted to a set of candidate gammas we
    can actually run (e.g. the ones benchmarked, optionally including 0 = no
    speculation). Identical maths to AdaptiveController._best_gamma; the
    candidate set is passed in so the same rule covers both the faithful
    (gamma >= 1) and the "may turn speculation off" (gamma >= 0) variants.
    """
    best_g, best = candidate_gammas[0], -1.0
    for g in candidate_gammas:
        score = expected_tokens_per_step(alpha_hat, g) / hw.macro_step_seconds(batch, g)
        if score > best:
            best, best_g = score, g
    return best_g


# ---------------------------------------------------------------------------
# TIER 2: online hooks (stretch goal -- requires a vLLM V1 proposer patch).
# ---------------------------------------------------------------------------
class AdaptiveSpecDecodeMixin:
    """
    Intended to sit on vLLM's V1 n-gram/EAGLE proposer. The two hooks are the
    only contact points the controller needs; the controller object itself is
    the unmodified simulator one, so sim and hardware stay consistent.
    """

    def __init__(self, *args, gamma_max: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self._ctrl = AdaptiveController(HardwareModel.load_calibrated(),
                                        gamma_max=gamma_max)

    # hook 1: how many tokens to speculate for the current running batch.
    def adaptive_num_spec_tokens(self, running_batch: int) -> int:
        return self._ctrl.choose_gamma(running_batch, step_index=0)

    # hook 2: feed the rejection sampler's accepted counts back as a FRACTION
    # (float -- rounding to an int biases the estimate toward the minimum gamma;
    # see controller.AdaptiveController.observe).
    def on_verify_complete(self, num_accepted: int, num_drafted: int,
                           gamma: int) -> None:
        if gamma <= 0 or num_drafted <= 0:
            return
        self._ctrl.observe(num_accepted / num_drafted, gamma)


# ---------------------------------------------------------------------------
# TIER 2, concrete: a reference monkeypatch of the V1 n-gram proposer.
#
# This is the per-step adaptive implementation in code form. It is a REFERENCE
# that has NOT been validated on a GPU: vLLM 0.11.0 fixes num_speculative_tokens
# at engine construction, so making gamma vary per step requires overriding the
# proposer's output length live, and the exact attribute names below
# (`k`/`num_speculative_tokens`, `propose`) must be checked against the
# installed vLLM build before use. We keep it separate from the Tier-1 path that
# produced every reported number, and we validate the policy itself in
# simulation (sim_adaptive_serving.py) rather than claim a measured online run.
# ---------------------------------------------------------------------------
def install_adaptive_ngram_proposer(llm, gamma_max: int = 4,
                                     candidate_gammas=(1, 2, 3, 4)):
    """Wrap the running engine's V1 n-gram proposer so the number of proposed
    tokens is chosen per step by the overhead-aware controller and the realized
    acceptance is fed back. Returns the controller for inspection.

    `llm` is a vllm.LLM. Call once after construction. No-op-safe: if the
    proposer cannot be located (API drift) it raises, rather than silently
    running a fixed gamma.
    """
    from controller import AdaptiveController  # local import: GPU-only path

    ctrl = AdaptiveController(HardwareModel.load_calibrated(), gamma_max=gamma_max)

    # Locate the proposer object on the V1 engine. Path is version-sensitive.
    try:
        worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker
        proposer = worker.model_runner.drafter            # NgramProposer / EagleProposer
    except AttributeError as e:
        raise RuntimeError("could not reach the V1 proposer; check vLLM version "
                           "and attribute path before using Tier 2") from e

    orig_propose = proposer.propose

    def propose(*args, **kwargs):
        # running batch size = number of sequences the scheduler passed this step
        running = kwargs.get("num_seqs") or _infer_batch(args)
        g = controller_gamma_for_batch(
            HardwareModel.load_calibrated(), int(running), ctrl.alpha_hat,
            list(candidate_gammas))
        _set_proposal_len(proposer, g)
        proposer._adaptive_last_gamma = g
        return orig_propose(*args, **kwargs)

    proposer.propose = propose
    # feedback is wired by the caller from the sampler's accepted/drafted counts:
    #   ctrl.observe(num_accepted / num_drafted, proposer._adaptive_last_gamma)
    proposer._adaptive_ctrl = ctrl
    return ctrl


def _infer_batch(args):
    for a in args:
        n = getattr(a, "num_reqs", None) or getattr(a, "num_seqs", None)
        if n:
            return n
    return 1


def _set_proposal_len(proposer, g: int) -> None:
    for attr in ("k", "num_speculative_tokens", "num_spec_tokens"):
        if hasattr(proposer, attr):
            setattr(proposer, attr, int(g))
            return
    raise RuntimeError("no settable proposal-length attribute on the proposer")
