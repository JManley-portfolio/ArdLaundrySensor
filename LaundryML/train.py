import pandas as pd
from pathlib import Path

dataFolder = Path("data/nov30")

files = list(dataFolder.glob("*spectrumData*.csv"))

df = pd.read_csv(files[0])

df["commaCount"] = df["value"].str.count(",")

# filter out invalid data
df = df[df["commaCount"] == 19].copy()

# Seperate data into individual bands
bands = df["value"].str.split(",", expand=True)

#convert to numeric data
bands = bands.apply(pd.to_numeric, errors="coerce")

# identify columns
bands.columns = [
    f"band_{i * 5}_{(i + 1) * 5}"
    for i in range(20)
]

df["time"] = pd.to_datetime(df["time"], utc=True)

dataset = pd.concat([df["time"], bands], axis=1)


print(df["time"].head())
print(df["time"].dtype)

print(dataset.head())
print(dataset.shape)

#print(bands.head())
#print(bands.shape)

#print(bands.isna().sum())