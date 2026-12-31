# customer-discovery-analysis
Analyze customer discovery interview data using Bayesian inference

# Customer Discovery Interview Analysis
This software was created in support of a research project, and is accompanied by a manuscript. The aim of this manuscript was to analyze customer discovery interview data using Bayesian inference to compute customer segment - value proposition (CS-VP) pair strengths.

## Data
The dataset used in this analysis is `_sample_input.csv`. It is an anonymized wide-format table where each row represents one interview, with columns for interview metadata, CS score, and individual VP scores.

## Research Questions:
   1. What quantitative insights can be extracted from a qualitative dataset? 
   2. How does censoring treatment impact SNR in a noisy dataset?
   3. Under which conditions does censoring improve signal detection? 
   4. Under which prior assumptions is Bayesian inference robust?

## How the Analysis Works: 
   1. per interview, a determination of whether the CS had an unmet need (CS Score = 1 or 0)
   2. per VP, a determination of whether a need was:
      - met (VP Score = 1)
      - not met (VP Score = 0)
      - not mentioned (VP Score = NaN)

Consequently, there were 4 valid outcomes for each CS-VP pair per interview:
   1. CS = 0, VP = 0 - implicit rejection of VP for CS with no unmet need
   2. CS = 1, VP = NaN - ambiguous rejection of VP for CS with unmet need
   3. CS = 1, VP = 0 - explicit rejection of VP for CS with unmet need
   4. CS = 1, VP = 1 - explicit acceptance of VP for CS with unmet need

Initially a naive approach was taken where no treatment was applied to the dataset. This approach produced results with low signal-to-noise ratio (SNR). Valid signals consisted of outcomes 1, 3, and 4, while outcome 2 was categorized as noise. The proposed treatment was to censor the ambiguous rejections.

## Requirements

- Python 3.9 or later (developed on Python 3.14)
- The packages listed in `requirements.txt`

## Setup

1. Clone or download this folder to your local machine, then navigate to the folder in your command line.

   ```bash
   cd <PATH TO>/customer-discovery-analysis
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\scripts\activate      # Windows
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```