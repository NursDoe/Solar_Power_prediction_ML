import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed_dataset1.csv")
df2 = pd.read_csv("data/processed_dataset2.csv")
df3 = pd.read_csv("data/processed_dataset3.csv")
print(df.shape[0])
print(df2.shape[0])
print(df3.shape[0])
print(df[df["POA_irradiance_Wm2"] > 20].shape[0])
print(df2[df2["POA_irradiance_Wm2"] > 20].shape[0])
print(df3[df3["POA_irradiance_Wm2"] > 20].shape[0])

