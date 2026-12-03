import pandas as pd
from pathlib import Path

## FUNCTIONS
# LABEL KNOWN STATE PERIODS
def labelPeriod(start, end, state):
    start = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end, tz="UTC")

    dataset.loc[
        (dataset["time"] >= start) &
        (dataset["time"] < end),
        "state"
    ] = state
# GRAB DATA
def loadSpectrum(dataFolder):
    dataFolder = Path(dataFolder)

    files = list(dataFolder.glob("*spectrumData*.csv"))

    df = pd.read_csv(files[0])

    df["commaCount"] = df["value"].str.count(",")
    # filter out invalid data
    df = df[df["commaCount"] == 19].copy()
    # Separate data into individual bands
    bands = df["value"].str.split(",", expand=True)
    # convert to numeric data
    bands = bands.apply(pd.to_numeric, errors="coerce")
    # identify columns by hertz range
    bands.columns = [
        f"band_{i * 5}_{(i + 1) * 5}"
        for i in range(20)
    ]
    # convert to UTC for consistency
    df["time"] = pd.to_datetime(df["time"], utc=True)
    # add to dataset
    dataset = pd.concat([df["time"], bands], axis=1)
    # Calculate spectral RMS and add to dataset
    dataset["spectralRMS"] = (
        bands.sum(axis=1) / 1000000.0
    ) ** 0.5
    # Add state labels
    dataset["state"] = "UNKNOWN"

    return dataset

# load data and combine
nov30 = loadSpectrum("data/nov30")
dec01 = loadSpectrum("data/dec01")
dec02 = loadSpectrum("data/dec02")

dataset = pd.concat([nov30, dec01, dec02], ignore_index=True)


# ADD KNOWN STATES
# Dryer-only test
labelPeriod("2026-12-01 02:21:00",
            "2026-12-01 03:45:00", "DRYER")

# Idle period before dryer test
labelPeriod("2026-12-01 00:50:00",
            "2026-12-01 02:15:00", "OFF")

# Idle period after dryer test
labelPeriod("2026-12-01 03:55:00",
            "2026-12-01 04:23:00", "OFF")

# Both machines running
labelPeriod("2026-11-30 23:07:00",
            "2026-11-30 23:54:00", "BOTH")

# Dryer continues after washer finishes
labelPeriod("2026-12-01 00:00:00",
            "2026-12-01 00:43:00", "DRYER")

# December 2 - Washer only
labelPeriod("2026-12-02 17:59:00",
            "2026-12-02 18:49:00", "WASHER")

# December 2 - Both off
labelPeriod("2026-12-02 18:55:00",
            "2026-12-02 19:20:00", "OFF")

# December 2 - Both running
labelPeriod("2026-12-02 19:28:00",
            "2026-12-02 20:08:00", "BOTH")

# December 2 - Dryer only
labelPeriod("2026-12-02 20:13:00",
            "2026-12-02 20:29:00", "DRYER")

# December 2 - Both off
labelPeriod("2026-12-02 20:35:00",
            "2026-12-02 21:50:00", "OFF")

# December 1 - Washer only
labelPeriod("2026-12-01 15:50:00",
            "2026-12-01 16:12:00", "WASHER")

# December 1 - Dryer only
labelPeriod("2026-12-01 16:48:00",
            "2026-12-01 16:49:00", "DRYER")

#Seperate training and testing data
# Exclude unlabeled observations
labeledData = dataset[dataset["state"] != "UNKNOWN"].copy()

# Define the separation date
splitDate = pd.Timestamp("2026-12-02", tz="UTC")

# Separate training and testing observations
trainData = labeledData[labeledData["time"] < splitDate].copy()
testData = labeledData[labeledData["time"] >= splitDate].copy()

print("\nTraining data:")
print(trainData["state"].value_counts())

print("\nTesting data:")
print(testData["state"].value_counts())


print(dataset["state"].value_counts())
print(dataset.groupby("state")["band_80_85"].describe())

print(pd.crosstab(
    dataset["time"].dt.date,
    dataset["state"]
))

### BEGIN LEARNING