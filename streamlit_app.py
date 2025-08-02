import streamlit as st
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch

st.title("🧠 Named Entity Recognition")
st.markdown("Using a pretrained BERT model for Named Entity Recognition")

sentence = st.text_area("Enter a sentence for NER tagging:", 
                       placeholder="e.g., Apple Inc. was founded by Steve Jobs in Cupertino.")

if st.button("Predict Entities"):
    if sentence.strip():
        try:
            with st.spinner("Loading model and making predictions..."):
                # Use a pretrained NER model
                ner_pipeline = pipeline("ner", 
                                       model="dbmdz/bert-large-cased-finetuned-conll03-english",
                                       tokenizer="dbmdz/bert-large-cased-finetuned-conll03-english",
                                       aggregation_strategy="simple")
                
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

for example in examples:
    if st.button(f"Try: {example}", key=example):
        st.text_area("Enter a sentence for NER tagging:", value=example, key="example_input")
