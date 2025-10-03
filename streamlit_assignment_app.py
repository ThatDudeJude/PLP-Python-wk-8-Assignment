import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns 
from wordcloud import WordCloud
import os

# Configure the page
st.set_page_config(
    page_title="CORD-19 Metadata Analysis",
    layout="wide",
)

# Set style for visualizations
sns.set_style("darkgrid")

#  Load Data

# Sample 300,000 random rows

sample_size = 300000
file_path = "metadata.csv"



def load_data_with_validation(file_path, sample_size=None):
    """
        Load data with error handling and validation
    """
    try: 
        # Check if the file exists 
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found in path: {file_path}")

        # Load data with sampling option
        if sample_size:            
            df = pd.read_csv(file_path, nrows=sample_size)
        else:            
            df = pd.read_csv(file_path)
            
        # Basic validation
        if df.empty:
            raise ValueError("Loaded Dataframe is empty")                
        
        return df
    except Exception as e:
        print(f"An error occured while loading the data: {e}")
        return None

def initial_inspection(df):
    """
        Comprehensive initial data inspection with error handling
    """
    try:
        st.header('Data Overview')
        
        initial_col1, initial_col2 = st.columns(2)
        
        # Provide an Overview Metrics        
        with initial_col1:
            st.metric("Total Rows:", len(df))
        with initial_col2:
            st.metric("Total Columns:", len(df.columns))
                
        # Show column names and their types        
        st.subheader("Column Info")
        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.values
        })
        
        info_col1, info_col2, info_col3 = st.columns([1, 3, 1])
        with info_col2:                           
            st.dataframe(column_info, width='stretch')
        
        
        # Showcase Sample Data
        st.subheader("Sample Data")
        
        # Let user show how may samples to show
        sample_size = st.slider("Number of sample rows to display", 
                                min_value=5, max_value=50, value=10)
        
        
        # Show sample data with option to see different samples
        if st.button("Refresh Sample"):
            st.session_state.sample_seed = np.random.randint(0, 1000)
            
        if 'sample_seed' not in st.session_state:
            st.session_state.sample_seed = 42
            
        sample_df = df.sample(n=sample_size, random_state=st.session_state.sample_seed)
        st.dataframe(sample_df, width='content')                    
    
    except Exception as e:
        print(f"Error during initial inspection: {str(e)}")


def assess_data_quality(df):
    """
        Comprehesive data quality assessment with exceptional handling
    """
    
    try:
        # Missing values assessment
        missing_values = pd.DataFrame({
            'Missing_Values_Count': df.isnull().sum(),
            'Missing_Values_Percentage': round((df.isnull().sum() / len(df)) * 100, 1),
            'Non-Null Count': df.notnull().sum().values,
            'Null Count': df.isnull().sum().values,
            'Null Percentage': (df.isnull().sum()/len(df) * 100).round(2).values            
        })
        
        st.dataframe(missing_values, width='stretch')        
        
        
        col1, col2 = st.columns(2)
        
        # Show data type distribution
        with col1: 
            st.subheader("Data Type Distribution")            
            dtype_counts = df.dtypes.value_counts() # Calculate Data Types
            fig, ax = plt.subplots(figsize=(8, 6))
            dtype_counts.plot(kind='pie', autopct='%1.1f%%', ax=ax)
            ax.set_ylabel('')
            ax.set_title('Distribution of Data Types')
            st.pyplot(fig)
            
        #  Show missing data 
        with col2: 
            st.subheader("Missing Data HeatMap")                
            missing_data = df.isnull()  # Calculate missing data
            print("missing", missing_data)
            fig, ax = plt.subplots(figsize=(12, 8))
            sns.heatmap(missing_data, yticklabels=False, cbar=True,
                        cmap='viridis', ax=ax)
            ax.set_title('Missing Data Pattern (Yellow = Missing)')
            st.pyplot(fig)
            print("Plotted missing data")
        # Duplicate analysis
        st.subheader("Duplicate Analysis")
        duplicate_rows = df.duplicated().sum()
        unique_data = pd.DataFrame({
            'Column Name': df.columns,
            'Unique Values:': [df[col].nunique() for col in df.columns],
            'Duplicate rows:': duplicate_rows,
            'Percentage of duplicate rows': f'{(duplicate_rows/len(df)) * 100:.2f} %'
        })
        
        st.dataframe(unique_data, width='stretch')
                
                    
    except Exception as e:
        print(f"Error during data quality assessment: {str(e)}")        
  
    
def clean_and_preprocess(df):
    """
        Data cleaning with robust error handling
    """
    try:
        df_clean = df.copy()
        original_shape = df_clean.shape
        
        print("Beginning data cleaning...")
        
        
        # Handle critical text columns
        text_columns = ['title', 'abstract', 'authors', 'journal']
        for col in text_columns:
            if col in df_clean.columns:
                # Strip whitespace
                df_clean[col] = df_clean[col].str.strip()
                # Fill NaN with placeholders
                df_clean[col] = df_clean[col].fillna('Unknown')
                print(f"Processed {col}")
                
        # Handle categorical columns
        categorical_cols = ['source_x', 'license']
        for col in categorical_cols:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].fillna('Unknown')
                print(f"Processed {col}")
        
        # Remove all completely empty rows
        total_initial_rows = len(df_clean)
        df_clean = df_clean.dropna(how='all')
        removed_rows = total_initial_rows - len(df_clean)
        print(f"Removed {removed_rows} completely empty rows")
                        
        # Handle date column
        if 'publish_time' in df_clean.columns:
            df_clean['publish_time'] = pd.to_datetime(
                df_clean['publish_time'], errors='coerce' 
            )
            print(f"Procesed publish_time")
            
        
        # Extract year and month and add them as columns
            
        df_clean['publication_year'] = df_clean['publish_time'].dt.year.astype('Int64')        
        print("Added publication_year")                                            
        print(f"Cleaning complete. Original shape: {original_shape} Current shape: {df_clean.shape}")
        
        return df_clean
        
    except Exception as e:
        print(f"Error during cleaning: {str(e)}")
        
        return None


def perform_temporal_analysis(df):
    """
        Analyze publication trends over time with interactive widget and perform error handling
    """
    
    try:
        if 'publish_time' not in df.columns:
            print("publish_time column not available")
            return None
        if 'publication_year' not in df.columns:
            print("publication_year column not available")
            return None
        if 'publication_month' not in df.columns:
            print('publication_month column not available')
        st.header("Temporal Analysis")
        cols = st.columns((0.3, 0.7), gap="medium")
        
        with cols[0]:
            # Year filter
            
            min_year = df['publication_year'].min()
            max_year = df['publication_year'].max()
            year_range = st.slider(
                "Publication Year Range",
                min_year, max_year, (min_year, max_year)
            )
            
        with cols[1]:
            # Filter papers by years
            filtered_years_df = df[(df['publication_year'].between(year_range[0], year_range[1]))]
            
            nested_col1, nested_col2 = st.columns(2)
            print("Columns")
            
            with nested_col1:
                st.metric("Total Papers:", len(filtered_years_df))                

            with nested_col2:
                st.metric("Unique Journals:", filtered_years_df['journal'].nunique())
                                    
            # Yearly trends
            st.subheader("Yearly Counts")
            yearly_counts = filtered_years_df['publication_year'].value_counts().sort_index()
            
            # center the counts table
            counts_col1, counts_col2, counts_col3 = st.columns([1, 2, 1])
            with counts_col2:
                st.dataframe(yearly_counts, width='stretch')
                                                                    
            print("Plotting Publication Trends")
            # Create plot
            st.subheader("Publication Trend")                                        
            fig, ax = plt.subplots(figsize=(10, 6))
            yearly_counts.plot(kind='line', ax=ax, marker='o')            
            ax.set_title('CORD-19 Research publications by year')                        
            ax.set_xlabel('Publication Year')
            ax.set_ylabel('Number of Papers')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)            
        
    except Exception as e:
        print(f"Error in temporal analysis: {str(e)}")    
    
def categorical_analysis(df):
    """
       Analyze the distribution of sources of publications and licenses and perform error handling
    """
    
    try:
        
        if 'source_x' in df.columns:
            st.header("Categorical Analysis")
            cols = st.columns((0.3, 0.7), gap="medium")
            
            with cols[0]:
                
                # source filter
                sources = st.multiselect(
                    "Data Sources",
                    options=df['source_x'].unique(),
                    default=df['source_x'].unique()[:3]
                )
            with cols[1]:    
                # Apply filters
                filtered_sources_df = df[df['source_x'].isin(sources)]                
                st.metric('Data sources', filtered_sources_df['source_x'].nunique())
                
                st.subheader("Sources Counts")                
                sources_counts = filtered_sources_df['source_x'].value_counts().sort_index()
                
                # center the counts table
                counts_col1, counts_col2, counts_col3 = st.columns([1, 3, 1])
                with counts_col2:                    
                    st.dataframe(sources_counts, width='stretch')
                
                st.subheader("Publication Sources Distribution")                
                fig, ax = plt.subplots(figsize=(12, 6))
                sources_counts.plot(kind='bar', ax=ax)
                plt.title('Publication Sources')
                ax.set_xlabel('Source')
                ax.set_ylabel('Number of Papers')
                
                st.pyplot(fig)
                
                        
        
            # License distribution
            if 'license' in df.columns:
                                                
                st.subheader("License Types")
                license_counts = df['license'].value_counts()
                
                
                # center the counts table and license plot
                counts_col1, counts_col2, counts_col3 = st.columns([1, 5, 1])
                with counts_col2:
                    # License counts
                    
                    table_col1, table_col2, table_col3 = st.columns([1, 5, 1])
                    with table_col2:
                        st.dataframe(license_counts, width='stretch')
                     
                    # License plots
                    plt.figure(figsize=(8, 8))
                    sns.countplot(data=df, x='license')
                    plt.title('Distribution of License Types')
                    plt.ylabel('Number of licenses')
                    plt.xlabel('License')
                    plt.xticks(rotation=45)                
                    st.pyplot(plt)
            
            
    
    except Exception as e:
        print(f"Error in categorical analysis: {str(e)}")

def analyze_journals(df):
    """
        Analyze journals in which the research papers are published with appropriate error handling
    """
    
    try:
        if 'journal' in df.columns:
            
            cols = st.columns((0.3, 0.7), gap="medium")
        
            with cols[0]:
                
                # Year filter
                
                min_year = int(df['publication_year'].min())
                max_year = int(df['publication_year'].max())
                                
                year_range = st.slider(
                    "Publication Year Range",
                    min_year, max_year, (min_year, max_year)
                )
            with cols[1]:
                filtered_years_df = df[(df['publication_year'].between(year_range[0], year_range[1]))]
                journals_count = filtered_years_df['journal'].value_counts()
                st.subheader(f'Top Journals Between {year_range[0]} and {year_range[1]}')
                
                # Number of journals slide selector
                number_of_top_journals = st.slider(
                    "Select the number of top journals", 4, 20, 5
                )
                top_journals = journals_count.head(number_of_top_journals)
                
                # center the top journals table
                counts_col1, counts_col2, counts_col3 = st.columns([1, 3, 1])
                with counts_col2:
                    st.dataframe(top_journals, width='stretch')            
                                
                                                                    
                # Create plot       
                fig, ax = plt.subplots()                                                                 
                ax.barh(top_journals.index, top_journals.values, color='skyblue')
                ax.set_title('Journals with Most Papers')                        
                ax.set_xlabel('Number of Papers from the journal')
                ax.set_ylabel('Journal')                                
                st.pyplot(fig)                                                                          

        
    except Exception as e:
        print(f"Error in additional analysis: {str(e)}")

def analyze_paper_titles(df):
    """
       Analyze the titles text for each paper with appropriate error handling
    """
    try:
        if 'title' in df.columns:
            
            # Basic Analysis of Title
            
            st.header('Interactive WordCloud')
            total_titles = df['title'].notna().sum()            
            all_titles = ''.join(df['title'].dropna().astype(str))
            total_words = len(all_titles.split())
            unique_words = len(set(all_titles.split()))
            all_words = (df['title'].dropna().str.lower().str.findall(r"\b[a-z]+(?:['-][a-z]+)*\b").explode())
            
            # Remove short words and stopwords
            stopwords = {'the', 'and', 'for', 'with', 'from', 'this', 'that', 'are', 'was', 'a', 'an', 
                         'or', 'at', 'to', 'of', 'by', 'up', 'about', 'into', 'through', 'during', 'before',
                         'after', 'above', 'below', 'between', 'among', 'is', 'were', 'be', 'been', 'being', 'have', 
                         'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 
                         'must', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
                         'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how', 'all', 'any', 
                         'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
                         'own', 'same', 'so', 'than', 'too', 'very', 'can', 'just', 'should', 'now', 'based', 'study', 
                         'analysis', 'effect', 'effects', 'role', 'new', 'use', 'used', 'using', 'approach', 'method', 
                         'methods', 'model', 'models', 'based', 'results', 'different', 'various', 'paper', 'article', 
                         'research', 'experimental', 'clinical', 'case', 'report'}
            
            # Filter all the words to remove stopwords
            filtered_words = all_words[
                (all_words.str.len() > 2)&
                (~all_words.isin(stopwords))
            ]
            
            cols = st.columns((0.4, 0.6), gap="medium")
            
            with cols[0]:
                # Slider to control how many top words to display
                top_n = st.slider("Select number of top words to display:", 10, 100, 30)
            
                                
            # Get words with most frequency
            top_words = filtered_words.value_counts().head(top_n)
            
            with cols[1]:
                            
                # Display summary
                col1, col2, col3 = st.columns(3)    
                with col1:
                    st.metric(" Total titles:", total_titles)
                    
                with col2:
                    st.metric(" Unique words:", unique_words)
                
                with col3:
                    st.metric(" Average words per title:", round(total_words/total_titles, 1))
            
            
                st.subheader("Top words in Paper Titles")
                words_col1, words_col2, words_col3 = st.columns([1, 2, 1])
                with words_col2:
                    st.dataframe(top_words, width='stretch')
            
            st.subheader("WordCloud")
            
            wordcount_col1, wordcount_col2, wordcount_col3 = st.columns([1, 6, 1])
            with wordcount_col2:
                wc = WordCloud(
                    width=1200, 
                    height=800, 
                    background_color='white',                    
                    max_words=top_n, 
                    colormap='viridis',
                    stopwords=stopwords,
                    relative_scaling=0.5,
                    random_state=42
                ).generate_from_frequencies(top_words.to_dict())
                    
                # display
                fig, ax = plt.subplots(figsize=(15, 8))
                ax.imshow(wc, interpolation='bilinear')
                ax.axis('off')
                ax.set_title(f"Word Cloud of Paper Titles \n({top_n}) most frequent words", fontsize=13)
                st.pyplot(fig, width='content')            
                                                                        
    except Exception as e:
        print(f"Error in additional analysis: {str(e)}")





    
        

df = load_data_with_validation(file_path, sample_size)

st.markdown("## CORD-19 Metadata Analysis") 
st.markdown("This dashboard presents key results from analysis performed on a sample of data extracted from a dataset containing information on over 1,000,000 research papers linked to the COVID-19 Open Research Dataset (CORD-19).")


tab1, tab2, tab3 = st.tabs([
    "Initial Inspection", "Data Quality Assessment", "Exploratory Data Analysis"
])

with tab1:
    initial_inspection_container = st.container(horizontal_alignment="center")
 
    with initial_inspection_container:
        initial_inspection(df)


with tab2:
     data_quality_container = st.container(horizontal_alignment="center")       
     
     with data_quality_container:
         assess_data_quality(df)

#  Perform cleaning and preprocessing
df_clean = clean_and_preprocess(df)        

with tab3:
    exploratory_data_analysis = st.container(horizontal_alignment="center")
    
    with exploratory_data_analysis:
        perform_temporal_analysis(df_clean)
        categorical_analysis(df_clean)
        analyze_journals(df_clean)   
        analyze_paper_titles(df_clean)  