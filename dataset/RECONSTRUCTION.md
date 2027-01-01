# Reconstructing withheld TimeCAP items

TimeCAP traces are not redistributed in this repository. The official
TimeCAP release has no license file, so the source series remain with
TimeCAP.

## What is released

`prediction.jsonl` contains the paper prediction protocol for the seven
TimeCAP series:

- weather: 24-hour windows, rain / not rain in the next 24 hours
- finance: 20-day windows, next-day decrease / neutral / increase with a 1% band
- healthcare: trailing 52-week exceedance for mortality and test-positive

The file contains identifiers, windows, and labels. It does not contain
TimeCAP values.

## How to rebuild

1. Obtain the official TimeCAP datasets from
   https://github.com/geon0325/TimeCAP.
2. Load the matching series:
   - `weather_ny`, `weather_sf`, `weather_hs`
   - `finance_sp500`, `finance_nikkei`
   - `healthcare_mortality`, `healthcare_positive`
3. Attach the same CSVs for paper prediction with:

```bash
python -m evaluation.run --task prediction --method window --model gpt-4o-0806 \
  --timecap-dir /path/to/TimeCAP --output output/prediction.jsonl
```

Weather rain labels are stored in the official TimeCAP release. Local
TimeCAP CSVs do not contain a complete rain-label column.

Paper evaluation uses the seven TimeCAP series named in the paper.
