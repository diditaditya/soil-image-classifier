# suppress warnings
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image

model = tf.keras.models.load_model('model.keras')

def predict(img_inf: Image, img_height=400, img_width=400):

    x = tf.keras.utils.img_to_array(img_inf)/255
    x = np.expand_dims(x, axis=0)
    img_infs = np.vstack([x])

    y_pred_inf_proba = model.predict(img_infs, batch_size=10)
    y_pred_inf_cls = np.argmax(y_pred_inf_proba)
    class_names = ['Alluvial soil', 'Black Soil', 'Clay soil', 'Red soil']
    idx_max = np.argmax(y_pred_inf_proba[0])
    y_pred_class_name = class_names[idx_max]

    return y_pred_class_name



def run():
    st.title('Soil Image Classifier')
    st.markdown('''
        Predict a soil type based on an image.

        The model is trained on the [Soil Image Dataset from Kaggle](https://www.kaggle.com/datasets/jayaprakashpondy/soil-image-dataset?select=Dataset).
        
        The supported soils are `Red soil`, `Black soil`, `Clay soil`, and `Alluvial soil`.

        Note: The model will still predict unrelated images.
    ''')

    uploaded_file = st.file_uploader('Upload image file', type='image', accept_multiple_files=False)

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:        
            st.image(image, caption='Uploaded File', width='stretch')

        with col2:
            if st.button('Classify the Soil!', type='primary', width='stretch'):
                resized = image.resize((400, 400))
                class_name = predict(resized)
                st.text(f'Prediction: {class_name}', width='stretch')

    



if __name__ == '__main__':
    run()