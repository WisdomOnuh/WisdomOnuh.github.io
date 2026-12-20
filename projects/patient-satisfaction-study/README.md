# Patient satisfaction study

**Question:** Which patient factors are linked to satisfaction with nursing care?

**Tools:** Python (pandas, SciPy, statsmodels, Matplotlib), Excel

**Data:** Survey responses from 268 patients and 283 nurses. The raw data is private and is not included here.

## What I did
- Cleaned the responses and scored 17 nursing care questions from 1 to 5.
- Checked the scale's reliability with Cronbach's alpha.
- Tested seven patient factors with t-tests and one-way ANOVA, with Tukey follow-up tests.
- Checked the factors together in a multiple linear regression.

## What I found
- The average score was 4.07 out of 5, and 72.8% of patients were highly satisfied.
- The scale was reliable (alpha = 0.975).
- Self-rated health was the only significant factor (F = 32.99, p < 0.001).
- Age, gender, marital status, education, previous admission and length of stay were not significant.

## Limits
- The survey shows a link, not a cause.
- The patient and nurse files share no ID, so nurse details could not be compared with patient scores.

## Run it
Put the two survey files in a `data` folder, then:

    pip install -r requirements.txt
    python analysis.py
