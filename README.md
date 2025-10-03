# CORD-19 Metadata Analysis Assignment

## Overview
This project analyzes metadata from a sample of 300,000 research papers in the CORD-19 dataset, showcasing data analysis, cleaning, visualization, and interactive dashboard skills in Python through a Jupyter notebook and Streamlit app.

## Dataset
The analysis is performed on the `metadata.csv` file from the CORD-19 dataset, which contains metadata on over 1,000,000 research papers related to COVID-19, SARS-CoV-2, and other coronaviruses. The metadata includes:

- Paper titles and abstracts
- Publication dates
- Authors and journals
- Source information (e.g., PMC, bioRxiv, medRxiv)
- Identifiers (DOI, PubMed ID, etc.)
- License information

For this assignment, we work with a sample of 300,000 papers from the full dataset.

Dataset source: [Kaggle CORD-19 Research Challenge](https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge)

## Contents
- **final_assignment.ipynb**: A Jupyter notebook performing data loading, cleaning, exploratory data analysis, and visualizations of publication trends, sources, journals, and title word frequencies.

- **streamlit_assignment_app.py**: An interactive Streamlit dashboard for exploring the CORD-19 metadata with filters, visualizations, and a word cloud.

- **Assignment.txt**: The assignment brief, outlining the objectives, dataset description, required tools, and step-by-step instructions for completing the analysis and building the Streamlit app.

## Installation and Setup
1. Install the required packages:
   ```bash
   pip install pandas matplotlib seaborn streamlit wordcloud
   ```
2. Download the `metadata.csv` file from the [Kaggle CORD-19 dataset](https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge) and place it in the project directory.

## Usage
1. Run the Jupyter notebook (`final_assignment.ipynb`) for a step-by-step analysis.
2. Launch the Streamlit app with:
   ```bash
   streamlit run streamlit_assignment_app.py
   ```

## Key Findings
- **Publication Trends**: The dataset shows a significant peak in research publications in 2020, reflecting the surge in COVID-19 research.
- **Top Sources**: The most common sources include PMC, bioRxiv, and medRxiv.
- **Top Journals**: Various medical and scientific journals are represented, with some publishing hundreds of COVID-19 related papers.
- **Title Analysis**: The most common words in paper titles are related to COVID-19, viruses, disease, infection, and related terms.
- **Data Quality**: There are significant missing values in some identifier columns (e.g., DOI, PubMed ID), and some duplicate entries exist.

## Assignment Learning Objectives
- Practice real-world data loading and exploration.
- Apply basic data cleaning and preparation techniques.
- Create meaningful visualizations and interactive dashboards.
- Present and document data insights effectively.

For more details, see the notebook and app in this repository.
