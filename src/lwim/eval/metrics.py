"""MCR-Bench metrics (Section 3.3 of the base paper) plus ours.

    Acc_t  = C_t / N
    Norm_t = C_t / C_neu
    Macro  = mean(Acc_fth, Acc_adv, Acc_irr)
    MRS    = 0.8 * Acc_adv / Acc_neu + 0.2 * Acc_irr / Acc_neu
    TIR    two variants: as in the equation (divided by N) and as in Table 1
           (adversarial divided by C_neu, faithful divided by N - C_neu); see decision P01.

Our additions: probe AUC and F1, fraction of items with an extra pass, mean latency and
first-token confidence per condition.
"""
