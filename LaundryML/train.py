import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
import joblib
from datetime import datetime
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt


# CONFIGURATION
retrainModel = False
# Washer rolling detection config
washerWindow = "300s"
washerThreshold = 0.25


# FUNCTIONS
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
    print(
        f"Invalid spectrum rows in {dataFolder}: "
        f"{bands.isna().any(axis=1).sum()}"
    )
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


# LOAD AND COMBINE DATA
nov30 = loadSpectrum("data/nov30")
dec01 = loadSpectrum("data/dec01")
dec02 = loadSpectrum("data/dec02")
unknownDates = loadSpectrum("data/unknownDate")

dataset = pd.concat([nov30, dec01, dec02, unknownDates], ignore_index=True)
print(f"Total samples: {len(dataset)}")

print(
    f"Duplicate timestamps: "
    f"{dataset['time'].duplicated().sum()}"
)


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

# CONFIRMED WASHER CYCLES

# Dec 6 - Detailed observed cycle
labelPeriod("2026-12-06 16:00:00", "2026-12-06 17:02:30", "WASHER")

# Dec 10 - Morning
labelPeriod("2026-12-10 14:37:00", "2026-12-10 15:31:40", "WASHER")

# Dec 10 - Evening
labelPeriod("2026-12-10 22:01:00", "2026-12-10 22:52:40", "WASHER")


# HIGH CONFIDENCE INFERRED WASHER CYCLES

# Dec 5
labelPeriod("2026-12-05 16:37:00", "2026-12-05 17:44:00", "WASHER")

# Dec 7
labelPeriod("2026-12-07 16:16:00", "2026-12-07 17:04:30", "WASHER")


# INFERRED DRYER CYCLES

# Dec 5
labelPeriod("2026-12-06 00:45:44", "2026-12-06 01:39:00", "DRYER")

# Dec 7
labelPeriod("2026-12-07 18:25:45", "2026-12-07 20:35:00", "DRYER")

# Dec 10
labelPeriod("2026-12-10 15:45:24", "2026-12-10 17:01:47", "DRYER")


# TRAINING AND TESTING SPLIT
labeledData = dataset[dataset["state"] != "UNKNOWN"].copy()
testDates = ["2026-12-02", "2026-12-10"]
testMask = labeledData["time"].dt.strftime("%Y-%m-%d").isin(testDates)

trainData = labeledData[~testMask].copy()
testData = labeledData[testMask].copy()


# MODEL CONFIGURATION AND TRAINING
# set path to save trained model
modelDir = Path(__file__).resolve().parent / "models"
modelDir.mkdir(exist_ok=True)

modelPath = modelDir / "laundryModel.joblib"

# 20 frequency bands and RMS as input for model
features = [f"band_{i}_{i+5}" for i in range(0, 100, 5)]
features.append("spectralRMS")
# Training model
X_train = trainData[features]
y_train = trainData["state"]

# Testing model
X_test = testData[features]
y_test = testData["state"]

# if no model or if retraining create new model parameters, train and save
if retrainModel or not modelPath.exists():
    model = DecisionTreeClassifier(
        max_depth=10,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)
    # Archive existing model before overwriting
    if modelPath.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        archivePath = modelDir / f"laundryModel_{timestamp}.joblib"
        archivePath.write_bytes(modelPath.read_bytes())
        print(f"Previous model archived: {archivePath.name}")

    # Save new model
    joblib.dump(model, modelPath)
    print("New model trained and saved")

else:
    model = joblib.load(modelPath)
    print("Existing model loaded")


# MODEL EVALUATION******************************************************************************
predictions = model.predict(X_test)

# calculate prediction accuracy with testing data
accuracy = accuracy_score(y_test, predictions)

print(f"Model accuracy: {accuracy * 100:.2f}%")

#print(classification_report(y_test, predictions))



# INDEPENDENT MACHINE DETECTION*****************************************************************
actualWasher = y_test.isin(["WASHER", "BOTH"])
actualDryer = y_test.isin(["DRYER", "BOTH"])

predictedWasher = pd.Series(predictions).isin(["WASHER", "BOTH"])
predictedDryer = pd.Series(predictions).isin(["DRYER", "BOTH"])

washerAccuracy = accuracy_score(actualWasher, predictedWasher)
dryerAccuracy = accuracy_score(actualDryer, predictedDryer)

print(f"\nWasher detection: {washerAccuracy * 100:.2f}%")
print(f"Dryer detection: {dryerAccuracy * 100:.2f}%")


# TEMPORAL SMOOTHING***************************************************8
continuous = dataset[
    dataset["time"].dt.strftime("%Y-%m-%d").isin(testDates)
].copy()

continuous = continuous.sort_values("time")

continuous["rawPrediction"] = model.predict(
    continuous[features]
)

continuous["washerRaw"] = continuous["rawPrediction"].isin(
    ["WASHER", "BOTH"]
)

continuous["dryerRaw"] = continuous["rawPrediction"].isin(
    ["DRYER", "BOTH"]
)

# Separate periods with missing sensor data
continuous["segment"] = (
    continuous["time"].diff() > pd.Timedelta("60s")
).cumsum()

# Calculate rolling washer detection
continuous["washerScore"] = 0.0

for _, group in continuous.groupby("segment"):

    rollingScore = (
        group.set_index("time")["washerRaw"]
        .rolling(washerWindow, min_periods=1)
        .mean()
    )

    continuous.loc[group.index, "washerScore"] = (
        rollingScore.to_numpy()
    )

continuous["washerSmoothed"] = (
    continuous["washerScore"] >= washerThreshold
)

# EVALUATE TEMPORAL SMOOTHING***************************************************
smoothedTest = continuous[
    continuous["state"] != "UNKNOWN"
].copy()

actualWasher = smoothedTest["state"].isin(
    ["WASHER", "BOTH"]
)

rawAccuracy = accuracy_score(
    actualWasher,
    smoothedTest["washerRaw"]
)

smoothedAccuracy = accuracy_score(
    actualWasher,
    smoothedTest["washerSmoothed"]
)

print("\nTEMPORAL SMOOTHING RESULTS")

print(f"Raw washer accuracy: {rawAccuracy * 100:.2f}%")

print(f"Smoothed washer accuracy: {smoothedAccuracy * 100:.2f}%")

print(f"Improvement: {(smoothedAccuracy - rawAccuracy) * 100:.2f} percentage points")


# COMBINED SMOOTHED MACHINE STATE*********************************************************
smoothedTest["smoothedPrediction"] = "OFF"

smoothedTest.loc[
    smoothedTest["washerSmoothed"],
    "smoothedPrediction"
] = "WASHER"

smoothedTest.loc[
    smoothedTest["dryerRaw"],
    "smoothedPrediction"
] = "DRYER"

smoothedTest.loc[
    smoothedTest["washerSmoothed"] &
    smoothedTest["dryerRaw"],
    "smoothedPrediction"
] = "BOTH"

combinedAccuracy = accuracy_score(
    smoothedTest["state"],
    smoothedTest["smoothedPrediction"]
)

print(f"\nCombined smoothed accuracy: {combinedAccuracy * 100:.2f}%")

print(classification_report(
    smoothedTest["state"],
    smoothedTest["smoothedPrediction"]
))


"""
# SMOOTHING PARAMETER OPTIMIZATION***********************************************8
windows = ["30s", "60s", "120s", "180s", "300s", "600s"]
thresholds = [0.25, 0.35, 0.5, 0.65, 0.75]

sweepResults = []

known = continuous["state"] != "UNKNOWN"

actual = continuous.loc[known, "state"].isin(
    ["WASHER", "BOTH"]
)

for window in windows:

    scores = pd.Series(0.0, index=continuous.index)

    for _, group in continuous.groupby("segment"):

        rolling = (
            group.set_index("time")["washerRaw"]
            .rolling(window, min_periods=1)
            .mean()
        )

        scores.loc[group.index] = rolling.to_numpy()

    for threshold in thresholds:

        predicted = scores.loc[known] >= threshold

        accuracy = accuracy_score(actual, predicted)

        falsePositives = ((~actual) & predicted).sum()
        falseNegatives = (actual & (~predicted)).sum()

        sweepResults.append({
            "window": window,
            "threshold": threshold,
            "accuracy": accuracy * 100,
            "falsePositives": falsePositives,
            "falseNegatives": falseNegatives
        })

sweepResults = pd.DataFrame(sweepResults)

print("\nSMOOTHING PARAMETER COMPARISON")

print(
    sweepResults.sort_values(
        "accuracy", ascending=False
    ).round(2).to_string(index=False)
)
"""

# Confusion Matrix for Model*******************************************************************************
"""
labels = ["OFF", "DRYER", "WASHER", "BOTH"]

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print(matrix)

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
).plot(cmap="Blues")

plt.title("Laundry Detection - Confusion Matrix")
"""

# ACTUAL VS. PREDICTED MACHINE STATE****************************************************************8
results = testData.copy()
results["predicted"] = predictions

results = results.sort_values("time")
results["smoothed"] = smoothedTest["smoothedPrediction"]
# MODEL DIAGNOSTICS ****************************************************************************

results["correct"] = (
    results["state"] == results["predicted"]
)

results["smoothedCorrect"] = (
    results["state"] == results["smoothed"]
)

results["date"] = results["time"].dt.strftime("%Y-%m-%d")

print("\nTraining accuracy:")
print(model.score(X_train, y_train) * 100)

print("\nAccuracy by date:")
print(
    (results.groupby("date")[
        ["correct", "smoothedCorrect"]
    ].mean() * 100).round(2)
)

print("\nAccuracy by date and state:")
print(
    (results.groupby(["date", "state"])[
        ["correct", "smoothedCorrect"]
    ].mean() * 100).round(2)
)

print("\nSpectral RMS by actual and RAW predicted state:")

print(
    results.groupby(["state", "predicted"])["spectralRMS"]
    .describe()
    .round(6)
)

plt.figure(figsize=(10, 6))

for actual, predicted in [
    ("OFF", "OFF"),
    ("WASHER", "WASHER"),
    ("WASHER", "OFF"),
    ("OFF", "WASHER")
]:

    group = results[
        (results["state"] == actual) &
        (results["predicted"] == predicted)
    ]

    plt.hist(
        group["spectralRMS"],
        bins=np.linspace(0, 0.1, 1001),
        alpha=0.4,
        density=False,
        label=f"{actual} -> {predicted}"
    )

plt.xlim(0.003, 0.008)
plt.xlabel("Spectral RMS")
plt.ylabel("Sample count")
plt.title("Washer Classification Errors")
plt.legend()
plt.grid(alpha=0.3)


# Map states and visualize predictions vs actual ******************************************************************
stateMap = {
    "OFF": 0,
    "DRYER": 1,
    "WASHER": 2,
    "BOTH": 3
}

for date, group in results.groupby("date"):

    plt.figure(figsize=(16, 6))

    plt.scatter(
        group["time"],
        group["state"].map(stateMap),
        label="Actual",
        s=12,
        alpha=0.6
    )

    plt.scatter(
        group["time"],
        group["predicted"].map(stateMap) + 0.15,
        label="Predicted",
        s=8,
        alpha=0.6
    )

    plt.scatter(
        group["time"],
        group["smoothed"].map(stateMap) + 0.30,
        label="Smoothed",
        color="green",
        s=8,
        alpha=0.6
    )

    plt.yticks(
        [0, 1, 2, 3],
        ["OFF", "DRYER", "WASHER", "BOTH"]
    )

    plt.xlabel("Time (UTC)")
    plt.ylabel("Machine state")
    plt.title(f"Actual vs Predicted - {date}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

plt.show()