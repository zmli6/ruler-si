"""Default constants of Ruler-SI (Section 3 and Appendix B of the paper)."""

#: Normal critical value used for the minimum detectable gain and the final lower confidence bound.
Q_ALPHA = 1.96

#: A comparison is checked every ``LOOK_EVERY`` tasks and at its cap.
LOOK_EVERY = 10

#: Early rejection is allowed from this many tasks on (and only before the cap).
N_FUTILITY = 30

#: Target probability of rejecting a candidate whose true gain equals the target gain delta.
BETA = 0.10

#: Learned stop gate: stop when the predicted probability that continuing changes the decision is at most TAU.
TAU = 0.0594604

#: Risk limit used by conformal risk control to choose TAU (in units of delta), and the loss clip.
EPSILON = 0.0975362
LOSS_CLIP = 2.0

#: Online noise scale: sigma_d is estimated from the first N_SIGMA_TASKS tasks of the first K_SIGMA comparisons.
N_SIGMA_TASKS = 10
K_SIGMA = 3
