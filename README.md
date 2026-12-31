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

## Requirements

- Python 3.9 or later (developed on Python 3.14)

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