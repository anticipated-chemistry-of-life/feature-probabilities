# Calibration exports an evidence ratio from the reduced logit

_Supersedes [ADR 0004](0004-calibration-exports-a-likelihood-ratio-against-incorrect-assignments.md) and [ADR 0006](0006-likelihood-ratio-is-fitted-on-score-alone.md) for what calibration fits and exports. Both still describe the likelihood ratio that `evaluate-calibration` compares against._

The likelihood ratio reads the CSI:FingerID score alone, and trusts top hits too little: on ground truth Features unseen by SIRIUS it gives the rank-1 candidate a mean posterior of about 5%, where about 10% are correct. Calibration now fits the reduced logit instead, one per Ionization mode, on unseen Features only. It scores all of a Feature's structure candidates and the Unknown molecule together, from the CSI:FingerID score, the Formula candidate's normalized SIRIUS score, SIRIUS's rank 1 and the Confidence scores.

With u_j the score of candidate j, z_f that of the Unknown molecule and n_f the number of the Feature's structure candidates, the export carries one value per candidate, the log evidence ratio:

ln r_j = u_j − z_f + ln n_f

The MRF weighs the Unknown molecule as ρ·n_f plus τ times the summed ratios of outside structures (MRF ADR-0018, ADR-0020). The ln n_f term cancels its n_f, so r_j takes the likelihood ratio's place in that formula unchanged. With every prior, ρ and τ at 1, the MRF's posterior is the reduced logit's.

## Evidence

Five folds by true InChIKey, unseen held-out Features, full ground truth (#82). The interval is a 95% bootstrap over true InChIKeys.

| | Positive | Negative |
|---|---|---|
| Log-loss, likelihood ratio | 1.608 | 1.586 |
| Log-loss, reduced logit | 1.404 | 1.495 |
| Log-loss, conditional logit | 1.368 | 1.411 |
| Reduced logit minus likelihood ratio | −0.203 [−0.213, −0.195] | −0.091 [−0.103, −0.080] |

## Considered Options

- **Keep the likelihood ratio.** Rejected on the evidence above.
- **The conditional logit**, which adds ln n_f, ion mass and Expansive search to z_f. It has the lowest log-loss, but it was not chosen: those inputs say whether the truth is listed, which may reflect the molecules MSnLib holds, and field runs hold others. This is a judgement. The ground truth cannot show how much of the advantage would carry over.
- **Export posterior probabilities.** Rejected: the MRF combines each candidate with its own prior, so it needs a ratio.
- **Export u_j and z_f in two columns.** Rejected: only their difference has a meaning, and the MRF would need a new formula.
- **Put the value in `log_correct_density` and 0 in `log_incorrect_density`.** The MRF would run unchanged. Rejected: neither column would hold a density.
- **Fit on seen Features too.** Rejected: the evidence is for fits on unseen Features, and SIRIUS does better on its own Training molecules than it will on most field molecules.

## Consequences

- **ρ changes meaning.** It becomes a correction to the odds of the Unknown molecule, and 1 means "as in the ground truth". The values fitted for the likelihood ratio (1.314 over both modes) must not be used with an evidence ratio. As before, 1 is a lower bound for field data, since library compounds are more likely to be listed.
- The MRF breaks until it reads the new column, and must change its default ρ at the same time. An evidence ratio and a likelihood ratio must never be mixed in one inference.
- A candidate's value depends on its whole Feature: the best CSI:FingerID score, the rank, the Confidence scores and n_f. Dropping rows between the export and the MRF changes n_f and biases the Unknown molecule.
- Without ln n_f in z_f, the odds of the Unknown molecule no longer grow with the number of structure candidates, as they did with ρ·n_f.
- High posteriors stay too high: unseen rank-1 candidates given 0.5 or more average 0.70 (positive) and 0.65 (negative), where 0.63 and 0.54 are correct.
- The fit needs SIRIUS's published training structures, so the first fit downloads them.
