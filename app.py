%%writefile app.py
# Importing the necessary libraries for UI, PDF processing, NLP, and Data Handling
import streamlit as st
import PyPDF2
from keybert import KeyBERT
import time
import pandas as pd

# Define a function to load the KeyBERT model and cache it to improve performance
@st.cache_resource
def load_model():
    # Returns a pre-trained KeyBERT model instance
    return KeyBERT()

# Initialize the model once and store it in a variable
kw_model = load_model()

# Set the title of the Streamlit web application
st.title("Comprehensive Keyword Extractor")
# Provide a brief description for the user interface
st.write("Upload a PDF to extract significant semantic keywords using Natural Language Processing.")

# Create a file uploader widget that accepts only PDF files
uploaded_file = st.file_uploader("Choose PDF", type=["pdf"])

# Check if the user has uploaded a file
if uploaded_file is not None:
    # Read the uploaded PDF file using PyPDF2
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    
    # Iterate through all the pages in the PDF and extract text
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            # Append extracted text from each page to the main text variable
            text += extracted
    
    # Check if any text was successfully extracted from the document
    if text:
        # Calculate the number of unique words to define a dynamic extraction limit
        unique_word_count = len(set(text.split()))
        # Set a cap for keywords to extract, ensuring it doesn't exceed word count or 200
        max_keywords = min(unique_word_count, 200) 
        
        # Inform the user that processing has started
        st.info(f"Processing document and extracting keywords...")
        # Start a timer to measure the performance of the extraction
        start_time = time.perf_counter()
        
        # Execute the keyword extraction using the KeyBERT model
        # use_mmr: Enables Maximal Marginal Relevance for diverse results
        # diversity: Set to 0.7 to ensure keywords are distinct and not repetitive
        keywords = kw_model.extract_keywords(
            text, 
            keyphrase_ngram_range=(1, 1), 
            stop_words='english', 
            use_mmr=True,
            diversity=0.7, 
            top_n=max_keywords 
        )
        
        # Stop the timer once extraction is complete
        end_time = time.perf_counter()
        
        # Transform the result into a list of dictionaries, filtering low-relevance scores
        keyword_data = [{"Keyword": kw[0], "Score": round(kw[1], 2)} for kw in keywords if kw[1] > 0.1]
        
        # If valid keywords are found, display them in the UI
        if keyword_data:
            # Convert the list into a Pandas DataFrame for better visualization
            df = pd.DataFrame(keyword_data)
            # Show a subheader with the total number of keywords found
            st.subheader(f"Extracted Results ({len(df)} Keywords)")
            # Display the total time taken for the process
            st.write(f"Extraction completed in {round(end_time - start_time, 2)} seconds.")
            # Render the data in a scrollable and searchable table
            st.dataframe(df, use_container_width=True)
            
            # Prepare the DataFrame as a CSV file for downloading
            csv = df.to_csv(index=False).encode('utf-8')
            # Add a button to allow users to download the keyword list as a CSV file
            st.download_button(
                label="Download Keywords as CSV", 
                data=csv, 
                file_name='extracted_keywords.csv', 
                mime='text/csv'
            )
        else:
            # Display a warning if the model couldn't find relevant keywords
            st.warning("No significant keywords were found in the provided document.")
    else:
        # Show an error if the PDF file has no readable text (e.g., scanned images)
        st.error("Could not read text from this PDF. Please ensure it is not an image-only scan.")
