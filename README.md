
# DTSC 2302 Movie Project

## What Makes a Movie Successful?

Analyzing the relationships between movie production budgets, box office revenue, and audience ratings.

### Group Members
- Iniya Sivaraj
- Yana Verma

### Dataset
The project analyzes 62 movies using a cleaned dataset attributed to The Movie Database (TMDB).

### Models
- Mean Prediction Baseline
- Linear Regression
- Decision Tree Regression
- Random Forest Regression

### How to Run

Open the terminal inside the downloaded repository and run:

```bash
cd DTSC2302_Analysis_Files
python3 -m pip install -r requirements.txt
python3 movie_analysis.py
```

The analysis generates exploratory visualizations, model evaluation metrics, and residual plots.

No API key is required.

### Key Findings
- Budget and revenue correlation: 0.763
- Budget and audience rating correlation: 0.377
- Linear regression achieved the highest R² for both prediction tasks.
- Production budget is more useful for predicting revenue than audience ratings.

### Limitations
The dataset contains only 62 movies and may not represent the entire film industry. Original data values and collection dates require further verification. Correlation does not imply causation.

### Course
DTSC 2302: Modeling and Society
University of North Carolina at Charlotte
Fall 2026
