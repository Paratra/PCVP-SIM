"""Statistical theory for VP-SIM: Fisher information and Cramer-Rao bound."""

from .crb import (
    fisher_information_q,
    crb_q,
    crb_q_single_direction,
    compute_crb_for_sim,
)

__all__ = [
    "fisher_information_q",
    "crb_q",
    "crb_q_single_direction",
    "compute_crb_for_sim",
]
