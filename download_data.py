import kagglehub

# Download latest version
path = kagglehub.dataset_download("mdriadulislam/loan-default-prediction-dataset")

print("Path to dataset files:", path)