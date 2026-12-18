"""
fmm_assess: FAIRMODE Modelling-Assessment Evaluation Tool.

A Python port of the FAIRMODE DeltaToolLight (DTL) IDL code, restricted
to the assessment workflow defined in JRC146736 (Thunis et al., 2026).

Computes every indicator in §3.3, §3.4, §3.7.1, §3.7.2 and §3.7.3 of
the Guidance Document, and renders the eight diagnostic diagrams.

Top-level entry point:

    from fmm_assess.pipeline import run_assessment
    results = run_assessment("./run.yaml")
"""
__version__ = "1.1.0"
