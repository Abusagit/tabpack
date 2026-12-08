"""Opt-in exact-candidate reuse for the grouped Muon preflight experiment."""


def install():
    from tabpackage.optim import MuonAdamWPack

    MuonAdamWPack._reuse_grouped_preflight = True
