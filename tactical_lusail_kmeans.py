import pandas as pd
from pycaret.clustering import load_model, predict_model
import streamlit as st
import streamlit.components.v1 as components

# Set page configurations
st.set_page_config(page_title="Tactical Lusail Cluster  Predictor", layout="wide")

# 1. Load the trained PyCaret model (cached so it only loads once)
@st.cache_resource
def get_model():
    # Make sure model is in the same directory as this script
    # tactical_lusail
    return load_model("tactical_lusail_kmeans")

model = get_model()

st.title("🏥 Tactical Lusail Cluster  Prediction Dashboard")
#st.link_button("Go to kaggle completion page", "https://www.kaggle.com/competitions/prediksi-biaya-operasional-cabang-odp-b-2-2026")
st.write("Visit [Kaggle competition page](https://www.kaggle.com/competitions/mission-lusail-clustering/overview) for more details.")

tactical_lusail_sample_train = pd.read_csv("tactical_lusail_sample_train.csv")
tactical_lusail_sample_test = pd.read_csv("tactical_lusail_sample_test.csv")

with st.expander("View Sample Train Data. "):
    st.info("chose rows from below selection box to test model")
    st.dataframe(tactical_lusail_sample_train, hide_index=True, use_container_width=True)

with st.expander("View Sample Unseen Data"):
    st.info("chose values from below selection box")
    st.dataframe(tactical_lusail_sample_test, hide_index=True, use_container_width=True)

# st.write("Fill out the client realted details below to check the Tactical Lusail Cluster  prediction.")


# 1. Let user choose between Train or Test sample
dataset_choice = st.radio("Choose dataset:", ["Train", "Test"], horizontal=True)
sample_df = tactical_lusail_sample_train if dataset_choice == "Train" else tactical_lusail_sample_test

# sample_df = elec_gen_sample_train  #for only train case. for both cases see above.

# 2. Let the user pick a row index
selected_idx = st.selectbox("Select a row to predict:", sample_df.index)
selected_row = sample_df.loc[selected_idx]

left_col, right_col = st.columns([2, 1])

with left_col:
    # 1. Reserve a spot ABOVE the form
    result_box = st.empty()
    result_box1 = st.empty()

with right_col:
    # 3. Dynamically build the form with all columns from that row
    with st.form("prediction_form"):
    
        # Submit button for the form
        submit_button = st.form_submit_button(label="🚀 Predict",type="primary")
        # st.write("Selected data is ...",dataset_choice,", row is...",selected_idx)
        st.write("Selected data is ...Train, row is...",selected_idx)
        
        user_inputs = {}
        
        for col in sample_df.columns:
            val = selected_row[col]
            is_null = pd.isna(val)
            
            if pd.api.types.is_integer_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else int(val), step=1)
            elif pd.api.types.is_float_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else float(val), step=0.01)
            else:
                user_inputs[col] = st.text_input(col, value="" if is_null else str(val)) 
    
        # # Submit button for the form  #this button moved to top of form.
        # submit_button = st.form_submit_button("Predict")

# 3. Handle Prediction Logic upon form submission
if submit_button:
    # Compile the form inputs into a dictionary matching your PyCaret model's features
    # input_data = {'text': text}    
    
    # Convert input dict to DataFrame
    df = pd.DataFrame([user_inputs])
    
    # with st.spinner("Calculating risk..."):
    with result_box.container():        
        # Make the prediction using PyCaret
        predictions = predict_model(model, data=df)  #clustering only
        # predictions = predict_model(model, data=df,round=2,raw_score=True)
        # predictions = predict_model(model, data=df,round=2)
        prediction_label = predictions["Cluster"].iloc[0]
        # prediction_score_1 = predictions["prediction_score_1"].iloc[0]
        # prediction_score_0 = predictions["prediction_score_0"].iloc[0]
        
        # Display the result to the user
        st.success("### Prediction Complete!")
        st.metric(label="Tactical Lusail Cluster  Result", value=f"Prediction : {prediction_label}")
        # st.metric(label="Risk Status Result", value=f"Class: {prediction_label}")
        # st.metric(label="Prediction Confidence Scores", value=f"Class 0 Score:{prediction_score_0}, Class 1 Score:{prediction_score_1}")

with result_box1.container():
    st.info("Few useful plots: cluster and tsne are interactive plots.")
    # st.image("tactical_lusail_clusters.png")
    # 2. Read and display the HTML in Streamlit
    with open('tactical_lusail_clusters.png', "r", encoding="utf-8") as f:
        html_code = f.read()
    
    components.html(html_code, height=600, scrolling=True)
  
    st.image("tactical_lusail_distance.png")

    # 2. Read and display the HTML in Streamlit
    with open('tactical_lusail_tsne.png', "r", encoding="utf-8") as h:
        html_code_h = h.read()
    
    components.html(html_code_h, height=600, scrolling=True)  
        

      
