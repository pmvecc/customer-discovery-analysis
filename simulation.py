import numpy as np
import pandas as pd

import processing

from scipy.stats import beta as beta_dist

from model import Model


def run_rejection_sweep(df, param_sweep, a_prior, b_prior, n_seeds=50, random_seed=15):
    """
    Sweep explicit rejection rate by converting implicit non-mentions to explicit rejections.
    """

    imp_mask = (df["CS_score"] == 1) & (df["VP_score"].isna())
    imp_idx = df[imp_mask].index

    records = []
    for rate in param_sweep:
        n_convert = int(len(imp_idx) * rate)
        for seed in range(n_seeds):
            np.random.seed(random_seed + seed)
            convert_idx = np.random.choice(imp_idx, size=n_convert, replace=False)
            df_mod = df.copy()
            df_mod.loc[convert_idx, "VP_score"] = 0

            sweep_m = Model(df=processing.df_to_wide_format(df_mod))
            beliefs, sample_sizes, priors = sweep_m.update_beliefs(
                None, True, a_prior, b_prior
            )

            for cs in sweep_m.cs:
                for vp in sweep_m.vps:
                    p = beliefs[cs][vp]
                    n = sample_sizes[cs][vp]
                    a_post = priors[cs][vp]["a"]
                    b_post = priors[cs][vp]["b"]
                    ci_lower = beta_dist.ppf(0.025, a_post, b_post)
                    ci_upper = beta_dist.ppf(0.975, a_post, b_post)
                    records.append(
                        {
                            "rejection_rate": rate,
                            "seed": seed,
                            "CS-VP": f"{cs}-{vp}",
                            "p": p,
                            "n": n,
                            "ci_lower": ci_lower,
                            "ci_upper": ci_upper,
                            "width": ci_upper - ci_lower,
                        }
                    )

    return pd.DataFrame(records)
