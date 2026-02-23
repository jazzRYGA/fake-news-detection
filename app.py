"""
Streamlit Web Application for Fake News Detection
Interactive UI for real-time fake news classification
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from inference import FakeNewsPredictor
from trust_score import TrustScoreCalculator
import os

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        padding-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .real-news {
        background-color: #E8F5E9;
        border-left: 5px solid #4CAF50;
    }
    .fake-news {
        background-color: #FFEBEE;
        border-left: 5px solid #F44336;
    }
    .uncertain {
        background-color: #FFF3E0;
        border-left: 5px solid #FF9800;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model (cached for performance)"""
    model_path = 'models/fake_news_model.pkl'
    
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please train the model first.")
        st.info("Run: python model_training.py to train the model")
        return None
    
    try:
        predictor = FakeNewsPredictor(model_path)
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


def create_gauge_chart(trust_score):
    """Create a gauge chart for trust score visualization"""
    
    # Determine color based on trust score
    if trust_score >= 81:
        color = "darkgreen"
    elif trust_score >= 61:
        color = "green"
    elif trust_score >= 41:
        color = "orange"
    elif trust_score >= 21:
        color = "orangered"
    else:
        color = "red"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = trust_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Trust Score", 'font': {'size': 24}},
        delta = {'reference': 50, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 20], 'color': '#FFCDD2'},
                {'range': [20, 40], 'color': '#FFE0B2'},
                {'range': [40, 60], 'color': '#FFF9C4'},
                {'range': [60, 80], 'color': '#C8E6C9'},
                {'range': [80, 100], 'color': '#A5D6A7'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def create_probability_chart(prob_real, prob_fake):
    """Create a bar chart for probability comparison"""
    
    fig = go.Figure(data=[
        go.Bar(
            x=['Real News', 'Fake News'],
            y=[prob_real * 100, prob_fake * 100],
            marker_color=['green', 'red'],
            text=[f'{prob_real*100:.2f}%', f'{prob_fake*100:.2f}%'],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title='Prediction Probabilities',
        yaxis_title='Probability (%)',
        yaxis_range=[0, 100],
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig


def main():
    """Main application function"""
    
    # Header
    st.markdown('<p class="main-header">🔍 Fake News Detector</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered News Authenticity Analyzer</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("""
        This application uses Machine Learning to detect fake news articles.
        
        **Technology Stack:**
        - TF-IDF Vectorization
        - Logistic Regression
        - NLP Text Processing
        
        **How to use:**
        1. Enter or paste news article text
        2. Click 'Analyze News'
        3. Review trust score and analysis
        """)
        
        st.header("📊 Trust Score Guide")
        st.write("""
        - **81-100**: Very High Trust ✅
        - **61-80**: High Trust 👍
        - **41-60**: Moderate Trust ⚠️
        - **21-40**: Low Trust ⚠️
        - **0-20**: Very Low Trust ❌
        """)
        
        st.header("⚙️ Settings")
        show_details = st.checkbox("Show Detailed Analysis", value=True)
        show_explanation = st.checkbox("Show Feature Importance", value=False)
    
    # Main content
    # Load model
    predictor = load_model()
    
    if predictor is None:
        st.stop()
    
    # Input methods
    input_method = st.radio(
        "Choose input method:",
        ["📝 Enter Text", "📄 Upload File"],
        horizontal=True
    )
    
    text_input = None
    
    if input_method == "📝 Enter Text":
        text_input = st.text_area(
            "Enter news article text:",
            height=200,
            placeholder="Paste or type the news article text here..."
        )
        
        # Example texts
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📰 Load Real News Example"):
                text_input = "Scientists at MIT have published groundbreaking research in Nature journal showing a new method for carbon capture that could significantly reduce greenhouse gas emissions. The peer-reviewed study demonstrates a 40% improvement in efficiency over existing technologies."
                st.rerun()
        
        with col2:
            if st.button("⚠️ Load Fake News Example"):
                text_input = "BREAKING NEWS!!! You won't BELIEVE what happened! Scientists SHOCKED by this discovery! Doctors HATE this one weird trick! Click NOW before it's BANNED! Share this with everyone!!!"
                st.rerun()
    
    else:
        uploaded_file = st.file_uploader("Upload a text file", type=['txt'])
        if uploaded_file is not None:
            text_input = uploaded_file.read().decode('utf-8')
            st.text_area("File content preview:", text_input[:500] + "...", height=150)
    
    # Analysis button
    if st.button("🔍 Analyze News", type="primary", use_container_width=True):
        if not text_input or text_input.strip() == "":
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("🤔 Analyzing article..."):
                # Get prediction
                if show_explanation:
                    result = predictor.predict_with_explanation(text_input)
                else:
                    result = predictor.predict_single(text_input)
                
                # Calculate trust analysis
                calculator = TrustScoreCalculator()
                trust_analysis = calculator.get_detailed_analysis(
                    result['probability_real'],
                    result['probability_fake']
                )
            
            # Display results
            st.markdown("---")
            st.header("📊 Analysis Results")
            
            # Main prediction
            prediction = result['prediction']
            trust_score = trust_analysis['trust_score']
            
            # Determine box class
            if trust_score >= 61:
                box_class = "real-news"
                icon = "✅"
            elif trust_score >= 41:
                box_class = "uncertain"
                icon = "⚠️"
            else:
                box_class = "fake-news"
                icon = "❌"
            
            # Prediction box
            st.markdown(f"""
            <div class="prediction-box {box_class}">
                <h2>{icon} Prediction: {prediction}</h2>
                <h3>Trust Level: {trust_analysis['trust_level']}</h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                st.plotly_chart(
                    create_gauge_chart(trust_score),
                    use_container_width=True
                )
            
            with col2:
                st.plotly_chart(
                    create_probability_chart(
                        result['probability_real'],
                        result['probability_fake']
                    ),
                    use_container_width=True
                )
            
            # Recommendation
            st.info(f"💡 **Recommendation:** {trust_analysis['recommendation']}")
            
            # Detailed analysis
            if show_details:
                st.markdown("---")
                st.subheader("📈 Detailed Analysis")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Confidence",
                        f"{trust_analysis['confidence']*100:.2f}%",
                        delta=None
                    )
                
                with col2:
                    st.metric(
                        "Real Probability",
                        f"{result['probability_real']*100:.2f}%",
                        delta=None
                    )
                
                with col3:
                    st.metric(
                        "Fake Probability",
                        f"{result['probability_fake']*100:.2f}%",
                        delta=None
                    )
            
            # Feature importance (if available)
            if show_explanation and 'top_fake_indicators' in result:
                st.markdown("---")
                st.subheader("🔎 Feature Importance Analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Top Fake News Indicators:**")
                    if result['top_fake_indicators']:
                        for item in result['top_fake_indicators']:
                            st.write(f"• {item['feature']} (score: {item['contribution']:.4f})")
                    else:
                        st.write("No strong fake indicators found")
                
                with col2:
                    st.write("**Top Real News Indicators:**")
                    if result['top_real_indicators']:
                        for item in result['top_real_indicators']:
                            st.write(f"• {item['feature']} (score: {item['contribution']:.4f})")
                    else:
                        st.write("No strong real indicators found")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem 0;'>
        <p><strong>⚠️ Disclaimer:</strong> This tool is for educational purposes. 
        Always verify news from multiple reliable sources.</p>
        <p>Built with ❤️ using Streamlit, scikit-learn, and NLTK</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()