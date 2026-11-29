import pandas as pd
from pycaret.clustering import load_model, predict_model
import streamlit as st
import streamlit.components.v1 as components

# Set page configurations
st.set_page_config(page_title="Beyond Stars  Predictor", layout="centered")

# 1. Load the trained PyCaret model (cached so it only loads once)
@st.cache_resource
def get_model():
    # Make sure model is in the same directory as this script
    # beyond_stars
    return load_model("beyond_stars_kmeans")

model = get_model()

st.title("🏥 Beyond Stars  Prediction Dashboard")
#st.link_button("Go to kaggle completion page", "https://www.kaggle.com/competitions/prediksi-biaya-operasional-cabang-odp-b-2-2026")
st.write("Visit [Kaggle competition page](www.kaggle.com/competitions/beyond-the-stars) for more details.")

beyond_stars_sample_train = pd.read_csv("beyond_stars_sample_train.csv")
# beyond_stars_sample_test = pd.read_csv("beyond_stars_sample_test.csv")

with st.expander("View Sample Train Data. "):
    st.info("chose rows from below selection box to test model")
    st.dataframe(beyond_stars_sample_train, hide_index=True, use_container_width=True)

# with st.expander("View Sample Unseen Data"):
    # st.info("chose values from below selection box")
    # st.dataframe(beyond_stars_sample_test, hide_index=True, use_container_width=True)

# st.write("Fill out the client realted details below to check the Beyond Stars  prediction.")


sample_df = beyond_stars_sample_train

# 2. Let the user pick a row index
selected_idx = st.selectbox("Select a row to predict:", sample_df.index)
selected_row = sample_df.loc[selected_idx]

# 3. Dynamically build the form with all columns from that row
with st.form("prediction_form"):
    user_inputs = {}
    
    for col in sample_df.columns:
        val = selected_row[col]
        # Use number_input for numbers, text_input for text/Russian sentences
        if pd.api.types.is_numeric_dtype(sample_df[col]):
            user_inputs[col] = st.number_input(col, value=float(val))
        else:
            user_inputs[col] = st.text_input(col, value=str(val))    

    # Submit button for the form
    submit_button = st.form_submit_button("Predict")

# 3. Handle Prediction Logic upon form submission
if submit_button:
    # Compile the form inputs into a dictionary matching your PyCaret model's features
    # input_data = {'text': text}    
    
    # Convert input dict to DataFrame
    df = pd.DataFrame([user_inputs])
    
    with st.spinner("Calculating risk..."):
        # Make the prediction using PyCaret
        predictions = predict_model(model, data=df)  #clustering only
        # predictions = predict_model(model, data=df,round=2,raw_score=True)
        # predictions = predict_model(model, data=df,round=2)
        prediction_label = predictions["Cluster"].iloc[0]
        # prediction_score_1 = predictions["prediction_score_1"].iloc[0]
        # prediction_score_0 = predictions["prediction_score_0"].iloc[0]
        
        # Display the result to the user
        st.success("### Prediction Complete!")
        st.metric(label="Beyond Stars  Result", value=f"Prediction : {prediction_label}")
        # st.metric(label="Risk Status Result", value=f"Class: {prediction_label}")
        # st.metric(label="Prediction Confidence Scores", value=f"Class 0 Score:{prediction_score_0}, Class 1 Score:{prediction_score_1}")
        st.info("Few useful plots: cluster and tsne are interactive plots.")
        # st.image("beyond_stars_clusters.png")
        # 2. Read and display the HTML in Streamlit
        with open('beyond_stars_clusters.png', "r", encoding="utf-8") as f:
            html_code = f.read()
        
        components.html(html_code, height=600, scrolling=True)
      
        st.image("beyond_stars_distance.png")

        # 2. Read and display the HTML in Streamlit
        with open('beyond_stars_tsne.png', "r", encoding="utf-8") as h:
            html_code_h = h.read()
        
        components.html(html_code_h, height=600, scrolling=True)  
        

      
