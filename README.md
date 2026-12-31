# customer-discovery-analysis
Analyze customer discovery interview data using Bayesian inference

# Customer Discovery Interview Analysis
This software was created in support of a research project, and is accompanied by a manuscript. The aim of this manuscript was to analyze customer discovery interview data using Bayesian inference to compute customer segment - value proposition (CS-VP) pair strengths. This code package will reproduce quantitative results and figures from the manuscript, and can also be used as a basis for your own analysis.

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

## Test conditions:
- **naive**: inference over the raw dataset, where VPs of value to the interview subject are scored 1 and all other hypotheses are scored 0.

- **censored**: inference over the dataset which accounts for non-exhaustive testing. Since failure to mention VPs does not necessarily indicate absence of need, the only true zeroes are explicit rejections and implicit rejections where the interview subject indicates no unmet needs.

## Priors used:
- **bayes_laplace**: Beta(alpha = 1, beta = 1)
- **bell_shaped_10**: Beta(alpha = 10, beta = 10)
- **beta_1_10**: Beta(alpha = 1, beta = 10)
- **beta_10_1**: Beta(alpha = 10, beta = 1)

Note: Asymmetrical priors skewed toward success are unlikely for a naive approach, but possible due to snowball sampling schemas employed during customer discovery interviews.

# 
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

## Running the analysis

Analysis scripts are located in `analysis.py`. To run all the methods: 

```bash
python analysis.py
```

Output saved to: `outputs/`

### Tables and Figures:
- **Table 1:** Summary statistic table comparing response metrics for all treatments
- **Table 2:** Summary statistic table comparing mean posterior likelihoods for all treatments
- **Figure 1:** Heatmaps comparing mean posterior likelihood and sample sizes for Naive and Censored treatments 
- **Figure 2:** Sensitivity analysis comparing all treatments
- **Table 3:** Rank correlation table comparing all treatments
- **Figure S1:** Heatmaps showing credible intervals for Naive and Censored treatments
- **Figure S2:** Scatter plots showing algorithm performance for simulated datasets