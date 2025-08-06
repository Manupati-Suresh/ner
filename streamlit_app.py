import streamlit as st
import re
import json
import time
from datetime import datetime
import ssl
import urllib.request
from typing import List, Dict, Any

# Configure page
st.set_page_config(
    page_title="AI Entity Extractor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .entity-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        border: 1px solid #e9ecef;
    }
    
    .example-button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        margin: 0.2rem;
        cursor: pointer;
        transition: all 0.3s;
    }
    
    .sidebar-content {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .highlight-person { background-color: #e3f2fd; padding: 2px 6px; border-radius: 4px; }
    .highlight-org { background-color: #e8f5e8; padding: 2px 6px; border-radius: 4px; }
    .highlight-loc { background-color: #fff3e0; padding: 2px 6px; border-radius: 4px; }
    .highlight-misc { background-color: #fce4ec; padding: 2px 6px; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

# Sidebar
with st.sidebar:
    st.markdown("### 🎛️ Control Panel")
    
    # Model selection
    model_option = st.selectbox(
        "Choose NER Model:",
        ["Rule-based (Fast)", "Spacy (Medium)", "BERT (Best Quality)"],
        help="Select the model based on your needs"
    )
    
    # Analysis options
    st.markdown("### ⚙️ Analysis Options")
    show_confidence = st.checkbox("Show Confidence Scores", value=True)
    highlight_text = st.checkbox("Highlight Entities", value=True)
    case_sensitive = st.checkbox("Case Sensitive", value=False)
    
    # Statistics
    if st.session_state.analysis_history:
        st.markdown("### 📊 Session Stats")
        total_analyses = len(st.session_state.analysis_history)
        st.metric("Total Analyses", total_analyses)
        
        # Most common entities
        all_entities = []
        for analysis in st.session_state.analysis_history:
            all_entities.extend([e['label'] for e in analysis.get('entities', [])])
        
        if all_entities:
            from collections import Counter
            most_common = Counter(all_entities).most_common(3)
            st.markdown("**Top Entity Types:**")
            for entity_type, count in most_common:
                st.write(f"• {entity_type}: {count}")

# Rule-based NER (fallback)
def rule_based_ner(text: str) -> List[Dict[str, Any]]:
    """Simple rule-based NER as fallback"""
    entities = []
    
    # Person patterns (capitalized names)
    person_pattern = r'\b[A-Z][a-z]+ [A-Z][a-z]+\b'
    for match in re.finditer(person_pattern, text):
        entities.append({
            'word': match.group(),
            'entity_group': 'PER',
            'start': match.start(),
            'end': match.end(),
            'score': 0.85
        })
    
    # Organization patterns
    org_patterns = [
        r'\b[A-Z][a-z]+ Inc\.?\b',
        r'\b[A-Z][a-z]+ Corp\.?\b',
        r'\b[A-Z][a-z]+ Company\b',
        r'\b[A-Z][a-z]+ Ltd\.?\b',
        r'\bApple\b', r'\bGoogle\b', r'\bMicrosoft\b', r'\bAmazon\b'
    ]
    
    for pattern in org_patterns:
        for match in re.finditer(pattern, text):
            entities.append({
                'word': match.group(),
                'entity_group': 'ORG',
                'start': match.start(),
                'end': match.end(),
                'score': 0.80
            })
    
    # Location patterns
    location_patterns = [
        r'\b[A-Z][a-z]+, [A-Z][a-z]+\b',  # City, State
        r'\bCalifornia\b', r'\bNew York\b', r'\bTexas\b', r'\bParis\b', r'\bLondon\b'
    ]
    
    for pattern in location_patterns:
        for match in re.finditer(pattern, text):
            entities.append({
                'word': match.group(),
                'entity_group': 'LOC',
                'start': match.start(),
                'end': match.end(),
                'score': 0.75
            })
    
    return entities

# SpaCy NER (medium quality)
@st.cache_resource
def load_spacy_model():
    """Load spaCy model with error handling"""
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        return nlp
    except:
        return None

def spacy_ner(text: str) -> List[Dict[str, Any]]:
    """SpaCy-based NER"""
    nlp = load_spacy_model()
    if nlp is None:
        return rule_based_ner(text)
    
    doc = nlp(text)
    entities = []
    
    for ent in doc.ents:
        # Map spaCy labels to our format
        label_map = {
            'PERSON': 'PER',
            'ORG': 'ORG', 
            'GPE': 'LOC',
            'LOC': 'LOC',
            'MISC': 'MISC'
        }
        
        entities.append({
            'word': ent.text,
            'entity_group': label_map.get(ent.label_, 'MISC'),
            'start': ent.start_char,
            'end': ent.end_char,
            'score': 0.90
        })
    
    return entities

# BERT NER (best quality)
@st.cache_resource
def load_bert_model():
    """Load BERT model with robust error handling"""
    try:
        # Disable SSL verification as fallback
        ssl._create_default_https_context = ssl._create_unverified_context
        
        from transformers import pipeline
        return pipeline("ner", 
                       model="dbmdz/bert-large-cased-finetuned-conll03-english",
                       aggregation_strategy="simple")
    except Exception as e:
        st.warning(f"BERT model unavailable: {str(e)[:100]}...")
        return None

def bert_ner(text: str) -> List[Dict[str, Any]]:
    """BERT-based NER with fallback"""
    model = load_bert_model()
    if model is None:
        return spacy_ner(text)
    
    try:
        return model(text)
    except Exception as e:
        st.warning(f"BERT prediction failed: {str(e)[:50]}...")
        return spacy_ner(text)

# Main header
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Entity Extractor</h1>
    <p>Advanced Named Entity Recognition with Multiple AI Models</p>
</div>
""", unsafe_allow_html=True)

# Input section
col1, col2 = st.columns([3, 1])

with col1:
    sentence = st.text_area(
        "📝 Enter your text for analysis:",
        placeholder="Type or paste any text here. Try: 'Apple Inc. was founded by Steve Jobs in Cupertino, California in 1976.'",
        height=120,
        help="Enter any text and our AI will identify people, organizations, locations, and other entities."
    )

with col2:
    st.markdown("### 🎯 Quick Examples")
    examples = [
        "Apple Inc. was founded by Steve Jobs in Cupertino, California.",
        "Barack Obama was the 44th President of the United States.",
        "Google's headquarters are located in Mountain View, California.",
        "The Eiffel Tower is located in Paris, France.",
        "Microsoft was founded by Bill Gates and Paul Allen in 1975."
    ]
    
    for i, example in enumerate(examples):
        if st.button(f"📄 Example {i+1}", key=f"ex_{i}", help=example):
            st.session_state.example_text = example

# Handle example selection
if 'example_text' in st.session_state:
    sentence = st.session_state.example_text
    del st.session_state.example_text

# Analysis button
if st.button("🚀 Analyze Text", type="primary", use_container_width=True):
    if sentence.strip():
        start_time = time.time()
        
        with st.spinner("🔍 Analyzing text with AI..."):
            # Select NER function based on model choice
            if model_option == "Rule-based (Fast)":
                results = rule_based_ner(sentence)
            elif model_option == "Spacy (Medium)":
                results = spacy_ner(sentence)
            else:  # BERT
                results = bert_ner(sentence)
        
        processing_time = time.time() - start_time
        
        # Store in history
        analysis_record = {
            'timestamp': datetime.now().isoformat(),
            'text': sentence,
            'entities': results,
            'model': model_option,
            'processing_time': processing_time
        }
        st.session_state.analysis_history.append(analysis_record)
        
        # Display results
        if results:
            # Metrics row
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown("""
                <div class="metric-card">
                    <h3>📊 Total Entities</h3>
                    <h2 style="color: #667eea;">{}</h2>
                </div>
                """.format(len(results)), unsafe_allow_html=True)
            
            with col2:
                unique_types = len(set(e['entity_group'] for e in results))
                st.markdown("""
                <div class="metric-card">
                    <h3>🏷️ Entity Types</h3>
                    <h2 style="color: #28a745;">{}</h2>
                </div>
                """.format(unique_types), unsafe_allow_html=True)
            
            with col3:
                avg_confidence = sum(e['score'] for e in results) / len(results)
                st.markdown("""
                <div class="metric-card">
                    <h3>🎯 Avg Confidence</h3>
                    <h2 style="color: #ffc107;">{:.1%}</h2>
                </div>
                """.format(avg_confidence), unsafe_allow_html=True)
            
            with col4:
                st.markdown("""
                <div class="metric-card">
                    <h3>⚡ Processing Time</h3>
                    <h2 style="color: #dc3545;">{:.2f}s</h2>
                </div>
                """.format(processing_time), unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Entity details
            st.markdown("### 🔍 Detected Entities")
            
            # Group entities by type
            entity_groups = {}
            for entity in results:
                entity_type = entity['entity_group']
                if entity_type not in entity_groups:
                    entity_groups[entity_type] = []
                entity_groups[entity_type].append(entity)
            
            # Display grouped entities
            for entity_type, entities in entity_groups.items():
                # Entity type header with icon
                type_icons = {
                    'PER': '👤', 'ORG': '🏢', 'LOC': '📍', 'MISC': '🏷️'
                }
                type_names = {
                    'PER': 'People', 'ORG': 'Organizations', 'LOC': 'Locations', 'MISC': 'Miscellaneous'
                }
                
                icon = type_icons.get(entity_type, '🏷️')
                name = type_names.get(entity_type, entity_type)
                
                st.markdown(f"#### {icon} {name} ({len(entities)})")
                
                # Display entities in columns
                cols = st.columns(min(3, len(entities)))
                for i, entity in enumerate(entities):
                    with cols[i % 3]:
                        confidence_text = f" (confidence: {entity['score']:.1%})" if show_confidence else ""
                        st.markdown(f"""
                        <div class="entity-card">
                            <strong>{entity['word']}</strong>{confidence_text}
                        </div>
                        """, unsafe_allow_html=True)
            
            # Highlighted text
            if highlight_text:
                st.markdown("### 🎨 Highlighted Text")
                highlighted_text = sentence
                
                # Sort entities by start position (reverse order for replacement)
                sorted_entities = sorted(results, key=lambda x: x['start'], reverse=True)
                
                for entity in sorted_entities:
                    start = entity['start']
                    end = entity['end']
                    entity_text = sentence[start:end]
                    
                    # Choose highlight class based on entity type
                    highlight_classes = {
                        'PER': 'highlight-person',
                        'ORG': 'highlight-org', 
                        'LOC': 'highlight-loc',
                        'MISC': 'highlight-misc'
                    }
                    
                    css_class = highlight_classes.get(entity['entity_group'], 'highlight-misc')
                    replacement = f'<span class="{css_class}">{entity_text}</span>'
                    
                    highlighted_text = highlighted_text[:start] + replacement + highlighted_text[end:]
                
                st.markdown(f'<div style="font-size: 1.1em; line-height: 1.6;">{highlighted_text}</div>', 
                           unsafe_allow_html=True)
            
            # Export options
            st.markdown("### 💾 Export Results")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # JSON export
                json_data = json.dumps(analysis_record, indent=2)
                st.download_button(
                    "📄 Download JSON",
                    json_data,
                    file_name=f"ner_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            
            with col2:
                # CSV export
                csv_data = "Entity,Type,Confidence,Start,End\n"
                for entity in results:
                    csv_data += f"{entity['word']},{entity['entity_group']},{entity['score']:.3f},{entity['start']},{entity['end']}\n"
                
                st.download_button(
                    "📊 Download CSV",
                    csv_data,
                    file_name=f"ner_entities_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
            
            with col3:
                # Text export
                text_data = f"NER Analysis Results\n{'='*50}\n\n"
                text_data += f"Text: {sentence}\n\n"
                text_data += f"Model: {model_option}\n"
                text_data += f"Processing Time: {processing_time:.2f}s\n\n"
                text_data += "Entities:\n"
                for entity in results:
                    text_data += f"- {entity['word']} ({entity['entity_group']}) - {entity['score']:.1%}\n"
                
                st.download_button(
                    "📝 Download TXT",
                    text_data,
                    file_name=f"ner_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
        
        else:
            st.info("🤔 No named entities found in the text. Try entering text with people, organizations, or locations.")
    
    else:
        st.warning("⚠️ Please enter some text to analyze.")

# Analysis history
if st.session_state.analysis_history:
    with st.expander("📚 Analysis History", expanded=False):
        for i, analysis in enumerate(reversed(st.session_state.analysis_history[-5:])):  # Show last 5
            st.markdown(f"""
            **Analysis #{len(st.session_state.analysis_history)-i}** - {analysis['model']} 
            ({datetime.fromisoformat(analysis['timestamp']).strftime('%H:%M:%S')})
            """)
            st.text(analysis['text'][:100] + "..." if len(analysis['text']) > 100 else analysis['text'])
            st.markdown(f"Found {len(analysis['entities'])} entities in {analysis['processing_time']:.2f}s")
            st.markdown("---")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>🤖 <strong>AI Entity Extractor</strong> | Powered by Advanced NLP Models</p>
    <p>Built with ❤️ using Streamlit • Multiple AI Models • Real-time Processing</p>
</div>
""", unsafe_allow_html=True)
            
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
