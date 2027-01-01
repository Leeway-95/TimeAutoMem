# General Operational Domain Policy

This policy applies to AIOps, Oracle, traffic, social, advertising, paired-simulation, and synthetic streams.

- Map domain clues onto the canonical patterns during reasoning. A load burst, alert storm, or CPU spike is a Sudden Spike Outlier. A deployment, failover, or baseline jump is a Level Shift Outlier.
- Interpret Sudden Spike Outlier as an incident, alert burst, or one-off event, with rapid reversion to the previous regime.
- Interpret Level Shift Outlier as a regime change (deployment, failure, policy change, or structural break) that establishes a new baseline.
- Interpret Upward/Downward Trend as sustained load growth or degradation, not as a single anomaly.
- Interpret Fixed Seasonality as a stable operational cycle (daily, weekly, or business cycle).
- Interpret Shifting Seasonality as a cycle whose period or amplitude changes after a regime change.
- Interpret Increased/Decreased Volatility as instability or stabilization of the monitored process.
- Prefer the highest-priority pattern when patterns overlap: outlier > trend > seasonality > volatility.
- Ground every conclusion in the retrieved temporal range and its caption.
