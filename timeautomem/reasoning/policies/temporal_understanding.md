# Temporal Understanding Policy

Identify the dominant temporal pattern in the requested range.

- Choose one label from: Sudden Spike Outlier, Level Shift Outlier, Upward Trend, Downward Trend, Fixed Seasonality, Shifting Seasonality, Increased Volatility, Decreased Volatility.
- If several patterns coexist, keep the highest-priority label: outlier, then trend, then seasonality, then volatility.
- Yes/No questions ask whether that pattern occurs in the given range. Other understanding questions ask for the pattern type itself.
- Use the evidence chain and pattern captions. Do not invent unseen intervals; acknowledge gaps explicitly.
- Return only the final answer in the required format.
