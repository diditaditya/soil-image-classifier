# Soil Image Classifier

This is a simple app made using [streamlit](https://streamlit.io) for classifiying soil image using a simple CNN model trained on this [dataset from Kaggle](https://www.kaggle.com/datasets/jayaprakashpondy/soil-image-dataset?select=Dataset).

# How to Run Locally

The better way is to use [python virtual environment](https://realpython.com/python-virtual-environments-a-primer/).

Once you have it set up, make sure the environment is activated, install the required libraries:
```sh
$ pip install -r requirements.txt
```

You need to also install streamlit:
```sh
$ pip install streamlit
```

Then run the app locally:
```sh
$ streamlit run streamlit_app.py
```