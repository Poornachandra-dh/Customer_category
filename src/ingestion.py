import pandas as pd

class DataIngestion:
    def __init__(self, file_path):
        self.file_path = file_path

    def load_data(self):
        print("Loading dataset...")
        return pd.read_csv(self.file_path)
