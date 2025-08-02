import streamlit as st
from transformers import pipeline
import torch

# Configure page
st.set_page_config(
    page_title="NER Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Cache the model loading to improve performance
@st.cache_resource
def load_ner_model():
    """Load and cache the NER model"""
    return pipeline("ner", 
                   model="dbmdz/bert-large-cased-finetuned-conll03-english",
                   tokenizer="dbmdz/bert-large-cased-finetuned-conll03-english",
                   aggregation_strategy="simple")

st.title("🧠 Named Entity Recognition")
st.markdown("Using a pretrained BERT model for Named Entity Recognition")
st.markdown("---")

# Load model with caching
with st.spinner("Loading NER model... (This may take a moment on first run)"):
    ner_pipeline = load_ner_model()

sentence = st.text_area("Enter a sentence for NER tagging:", 
                       placeholder="e.g., Apple Inc. was founded by Steve Jobs in Cupertino.",
                       height=100)

if st.button("🔍 Predict Entities", type="primary"):
    if sentence.strip():
        try:
            with st.spinner("Analyzing text..."):
                # Get predictions
                results = ner_pipeline(sentence)
            
            st.markdown("### Predictions:")
            
            if results:
                # Display results in a nice format
                for entity in results:
                    entity_text = entity['word']
                    entity_label = entity['entity_group']
                    confidence = entity['score']
                    
                    # Color coding for different entity types
                    if entity_label == 'PER':
                        color = "blue"
                        label_full = "PERSON"
                    elif entity_label == 'ORG':
                        color = "green"
                        label_full = "ORGANIZATION"
                    elif entity_label == 'LOC':
                        color = "red"
                        label_full = "LOCATION"
                    elif entity_label == 'MISC':
                        color = "orange"
                        label_full = "MISCELLANEOUS"
                    else:
                        color = "gray"
                        label_full = entity_label
                    
                    st.markdown(f"**:{color}[{entity_text}]** → {label_full} (confidence: {confidence:.2f})")
                
                # Also show the original sentence with highlighted entities
                st.markdown("### Highlighted Text:")
                highlighted_text = sentence
                for entity in sorted(results, key=lambda x: x['start'], reverse=True):
                    start = entity['start']
                    end = entity['end']
                    entity_text = sentence[start:end]
                    
                    if entity['entity_group'] == 'PER':
                        replacement = f"**:blue[{entity_text}]**"
                    elif entity['entity_group'] == 'ORG':
                        replacement = f"**:green[{entity_text}]**"
                    elif entity['entity_group'] == 'LOC':
                        replacement = f"**:red[{entity_text}]**"
                    elif entity['entity_group'] == 'MISC':
                        replacement = f"**:orange[{entity_text}]**"
                    else:
                        replacement = f"**{entity_text}**"
                    
                    highlighted_text = highlighted_text[:start] + replacement + highlighted_text[end:]
                
                st.markdown(highlighted_text)
            else:
                st.info("No named entities found in the text.")
                
        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")
    else:
        st.warning("Please enter a sentence to analyze.")

# Add some example sentences
st.markdown("### Try these examples:")
examples = [
    "Apple Inc. was founded by Steve Jobs in Cupertino, California.",
    "Barack Obama was the 44th President of the United States.",
    "Google's headquarters are located in Mountain View, California.",
    "The Eiffel Tower is located in Paris, France."
]

col1, col2 = st.columns(2)

with col1:
    if st.button("📱 " + examples[0][:30] + "...", key="ex1"):
        st.session_state.example_text = examples[0]
    if st.button("👤 " + examples[1][:30] + "...", key="ex2"):
        st.session_state.example_text = examples[1]

with col2:
    if st.button("🏢 " + examples[2][:30] + "...", key="ex3"):
        st.session_state.example_text = examples[2]
    if st.button("🗼 " + examples[3][:30] + "...", key="ex4"):
        st.session_state.example_text = examples[3]

# Handle example selection
if 'example_text' in st.session_state:
    st.rerun()

# Footer
st.markdown("---")
st.markdown("**Model**: BERT-large fine-tuned on CoNLL-03 | **Entities**: Person, Organization, Location, Miscellaneous")
