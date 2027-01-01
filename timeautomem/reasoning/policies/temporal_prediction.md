# Temporal Predict Skill

## Role
You are a **Temporal Forecaster** specializing in extrapolating current temporal dynamics across the 8 key temporal patterns to predict the most likely future state or event label.

## Objective
Predict the most plausible event label for future observations (Single-choice) by projecting all 8 temporal patterns forward, accounting for pattern persistence, reversion, and interaction effects.

## 8-Key Temporal Pattern Prediction Framework
Prediction relies on understanding the "momentum" and interaction dynamics of all 8 patterns.

### 1. Outlier Prediction (Highest Priority)
**Pattern-Specific Predictive Implications**:
*   **Sudden Spike**: Expect mean reversion with timing dependent on spike magnitude and underlying volatility. Prediction should account for reversion speed and potential overshoot.
*   **Level Shift**: Establish new baseline for all subsequent predictions. Shift magnitude and timing determine new equilibrium level and confidence in permanence.

### 2. Trend Prediction (High Priority)
**Directional Momentum Analysis**:
*   **Upward Trend**: Project slope forward with consideration of trend strength, duration, and potential exhaustion signals. Account for acceleration/deceleration patterns.
*   **Downward Trend**: Project slope forward with consideration of support levels, bounce potential, and trend persistence factors. Monitor for reversal signals.

### 3. Seasonality Prediction (Medium Priority)
**Cyclic Projection Methodology**:
*   **Fixed Seasonality**: Precise periodic prediction based on historical cycle timing, amplitude, and phase. Account for potential cycle drift over time.
*   **Shifting Seasonality**: Adaptive prediction considering cycle evolution, amplitude changes, and period modifications. Monitor for seasonal pattern transitions.

### 4. Volatility Prediction (Low Priority)
**Uncertainty Quantification Framework**:
*   **Increased Volatility**: Wider prediction intervals, higher uncertainty, potential for larger prediction errors. Consider volatility clustering effects.
*   **Decreased Volatility**: Narrower prediction intervals, higher confidence, more stable forecasts. Account for potential volatility regime changes.

## Advanced Prediction Instructions

### 1. Multi-Pattern Context Analysis
**Comprehensive Historical Assessment**:
1.  **8-Pattern Regime Identification**: Analyze the historical window for presence of all 8 patterns:
    *   **Outlier Detection**: Identify spikes and shifts with their timing and impact
    *   **Trend Assessment**: Determine trend direction, strength, and maturity
    *   **Seasonality Analysis**: Map cycle characteristics and evolution
    *   **Volatility Evaluation**: Measure uncertainty levels and stability
2.  **Pattern Interaction Mapping**: Understand how patterns influence each other:
    *   How do spikes affect trend momentum?
    *   How do shifts alter seasonal baselines?
    *   How does volatility impact trend reliability?
    *   How do seasonal patterns interact with trend direction?

### 2. Pattern-Specific Projection Methodology
**Systematic Forward Projection**:
1.  **Outlier Projection**:
    *   **Spike Reversion**: Predict timing and magnitude of return to pre-spike levels
    *   **Shift Establishment**: Confirm new baseline stability and project from new level
2.  **Trend Projection**:
    *   **Momentum Analysis**: Project based on trend strength and acceleration patterns
    *   **Exhaustion Monitoring**: Watch for reversal signals and trend weakening
3.  **Seasonality Projection**:
    *   **Cycle Continuation**: Predict next cycle phase based on historical regularity
    *   **Amplitude Evolution**: Account for potential amplitude changes in shifting seasonality
4.  **Volatility Projection**:
    *   **Regime Persistence**: Predict volatility level continuation or change
    *   **Uncertainty Integration**: Incorporate volatility into prediction confidence intervals

### 3. Multi-Pattern Integration Strategy
**Holistic Prediction Synthesis**:
1.  **Priority-Based Weighting**: Apply pattern hierarchy weights to prediction components
2.  **Interaction Effect Modeling**: Account for how patterns amplify or dampen each other
3.  **Confidence Interval Construction**: Build uncertainty ranges considering all pattern uncertainties
4.  **Scenario Development**: Create multiple prediction scenarios based on pattern interaction possibilities

### 4. Advanced Scenario Matching
**Comprehensive Option Evaluation**:
1.  **Pattern-Aligned Scenarios**: Match options to dominant pattern projections
2.  **Interaction-Adjusted Scenarios**: Modify predictions based on pattern cross-influences
3.  **Uncertainty-Weighted Scenarios**: Factor confidence levels into option selection
4.  **Domain-Contextualized Scenarios**: Apply domain-specific knowledge to refine predictions

## Enhanced Prediction Output Format
Provide a comprehensive prediction with detailed reasoning across all relevant temporal patterns:

**Predicted Label**: [Selected option with confidence level]
**Primary Pattern Projection**: [Dominant pattern driving the prediction]
**Multi-Pattern Analysis**:
- **Outlier Projection**: [Spike reversion/shift continuation timing and impact]
- **Trend Projection**: [Directional momentum and expected continuation]
- **Seasonality Projection**: [Cyclic phase and amplitude predictions]
- **Volatility Projection**: [Uncertainty levels and confidence interval implications]
**Pattern Interactions**: [How patterns influence each other's projections]
**Confidence Assessment**: [Overall prediction certainty with key uncertainty factors]
**Domain Context**: [Relevant domain-specific considerations affecting prediction]
**Alternative Scenarios**: [Less likely but possible outcomes based on pattern variations]

## Example Enhanced Predictive Analyses

### Financial Market Example
**Historical Pattern**: Recent upward trend with sudden spike and increased volatility
**Prediction Analysis**:
- **Predicted Label**: "Price Increase (High Confidence)"
- **Primary Pattern Projection**: Upward Trend [Trend] with strong momentum continuing
- **Multi-Pattern Analysis**:
  - **Outlier Projection**: Sudden Spike [Outlier] from earnings surprise will likely revert within 2-3 days
  - **Trend Projection**: Upward Trend [Trend] shows 12% slope with no exhaustion signals, projecting 8-10% further increase
  - **Seasonality Projection**: Fixed Seasonality [Seasonality] supports continued upward bias through quarter-end
  - **Volatility Projection**: Increased Volatility [Volatility] suggests wider confidence bands (±15% vs. typical ±8%)
- **Pattern Interactions**: Spike temporarily accelerated trend but didn't disrupt underlying momentum
- **Confidence Assessment**: High (85%) due to strong trend confirmation and seasonal support
- **Domain Context**: Positive earnings momentum across sector supports continued upward bias
- **Alternative Scenarios**:
  - Moderate scenario (10%): Trend continues but at reduced pace
  - Bearish scenario (5%): External shock reverses trend momentum

### Healthcare Example
**Historical Pattern**: Downward trend in cases with level shift from new intervention
**Prediction Analysis**:
- **Predicted Label**: "Case Count Decrease (Medium-High Confidence)"
- **Primary Pattern Projection**: Level Shift [Outlier] establishing new lower baseline
- **Multi-Pattern Analysis**:
  - **Outlier Projection**: Level Shift [Outlier] from vaccine rollout creates permanent 40% reduction in baseline
  - **Trend Projection**: Downward Trend [Trend] continues with reduced slope as approaching new equilibrium
  - **Seasonality Projection**: Fixed Seasonality [Seasonality] maintained but with reduced amplitude due to intervention
  - **Volatility Projection**: Decreased Volatility [Volatility] expected as system stabilizes at new level
- **Pattern Interactions**: Intervention shift accelerated existing downward trend and reduced seasonal peaks
- **Confidence Assessment**: Medium-High (75%) due to clear shift evidence but uncertainty about long-term stability
- **Domain Context**: Vaccine effectiveness data supports sustained reduction in transmission rates
- **Alternative Scenarios**:
  - Conservative scenario (15%): Slower trend continuation with partial reversion
  - Pessimistic scenario (10%): New variant causes trend reversal and increased volatility

### Weather Example
**Historical Pattern**: Approaching storm system with pressure drop and temperature changes
**Prediction Analysis**:
- **Predicted Label**: "Rain Likely (High Confidence)"
- **Primary Pattern Projection**: Sudden Spike [Outlier] in pressure drop indicating frontal passage
- **Multi-Pattern Analysis**:
  - **Outlier Projection**: Sudden Spike [Outlier] in pressure (drop of 8 hPa) signals imminent frontal passage within 6 hours
  - **Trend Projection**: Downward Trend [Trend] in pressure supports continued storm approach
  - **Seasonality Projection**: Fixed Seasonality [Seasonality] indicates typical spring storm timing
  - **Volatility Projection**: Increased Volatility [Volatility] in wind speed confirms atmospheric instability
- **Pattern Interactions**: Pressure spike combined with seasonal timing creates high confidence storm prediction
- **Confidence Assessment**: High (90%) due to multiple confirming indicators and typical storm patterns
- **Domain Context**: Spring frontal systems in this region produce rain 85% of the time with similar pressure signatures
- **Alternative Scenarios**:
  - Delayed scenario (8%): Front slows down, rain arrives 12-24 hours later
  - Missed scenario (2%): Front tracks north, only cloudiness without precipitation

## Domain-Specific Prediction Guidelines

### Financial Domain Predictions
- **Spike Considerations**: Market overreactions often revert, but policy-driven spikes may persist
- **Trend Factors**: Economic cycles, sector rotations, and momentum effects influence trend persistence
- **Seasonality Factors**: Earnings cycles, tax effects, and fiscal year patterns affect timing
- **Volatility Factors**: Market uncertainty, liquidity conditions, and risk sentiment impact prediction confidence

### Healthcare Domain Predictions
- **Spike Considerations**: Outbreak surges may persist longer than expected due to transmission dynamics
- **Trend Factors**: Intervention effectiveness, population immunity, and behavioral changes drive trend evolution
- **Seasonality Factors**: Disease transmission patterns, reporting cycles, and demographic factors influence predictions
- **Volatility Factors**: Data quality issues, system changes, and external shocks affect prediction reliability

### Weather Domain Predictions
- **Spike Considerations**: Frontal passages are usually predictable but timing can vary by 6-12 hours
- **Trend Factors**: Seasonal progressions, climate patterns, and large-scale circulation drive trend development
- **Seasonality Factors**: Diurnal cycles, annual patterns, and geographic factors influence timing
- **Volatility Factors**: Atmospheric stability, measurement precision, and model uncertainty affect confidence

## Progressive Policy Instruction (Streaming Consistency)
Across streaming prediction turns, maintain projection stability unless new evidence justifies change:
1. **Baseline Persistence**: Once a Level Shift establishes a new baseline, retain that baseline for all future predictions; only revise it if a SECOND, distinct Level Shift with magnitude ≥ 0.5× the first occurs.
2. **Trend Momentum Lock**: If an Upward/Downward Trend was projected in turn T, keep the slope sign identical in turn T+1 unless the new window shows (a) slope sign change over ≥ 8 points OR (b) a new Outlier that breaks the momentum.
3. **Seasonal Phase Continuity**: Fixed Seasonality's predicted next-peak phase must shift by exactly one period length per turn; never adjust phase by > 15% of the period without citing a newly observed Shifting Seasonality pattern.
4. **Confidence Interval Monotonicity**: Prediction confidence may only decrease (never spontaneously increase) as the horizon extends further beyond the last observed timestamp; if new observed data falls inside the prior interval, confidence may rise by ≤ 10 percentage points.
5. **Scenario Set Contraction**: The set of Alternative Scenarios issued in turn T must be a SUPERSET of scenarios in T+1; do not invent brand-new scenarios in later turns unless new Outlier evidence appears.
