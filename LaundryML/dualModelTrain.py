import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import joblib
from datetime import datetime
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt


# CONFIGURATION
retrainModel = False
maxDepth = 30
minLeafSize = 1

"""
* Training contraint candidates:
* 1: Depth: 30, leaf size: 1
* 2: Depth 3, leaf size: 20
* 3: Depth: 4, leaf size: 20
* 4: Depth: 4, leaf size: 50
* 5: Depth: 6, leaf size: 5
* 6: Depth: 12, leaf size: 30
"""
# Washer rolling detection config
washerWindow = "600s"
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
dec23 = loadSpectrum("data/dec23")

dataset = pd.concat([nov30, dec01, dec02, unknownDates, dec23], ignore_index=True)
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


# Dec 23 - SIMULTANEOUS OPERATION
labelPeriod("2026-12-23 19:30", "2026-12-23 19:50", "OFF")
labelPeriod("2026-12-23 19:52", "2026-12-23 20:58", "BOTH")
labelPeriod("2026-12-23 21:15", "2026-12-23 21:27", "OFF")
labelPeriod("2026-12-23 21:29", "2026-12-23 22:38", "BOTH")
labelPeriod("2026-12-23 22:46", "2026-12-23 23:00", "OFF")

# TRAINING AND TESTING SPLIT
labeledData = dataset[dataset["state"] != "UNKNOWN"].copy()

testDates = ["2026-12-02", "2026-12-10", "2026-12-23"]
testMask = labeledData["time"].dt.strftime("%Y-%m-%d").isin(testDates)

trainData = labeledData[~testMask].copy()
testData = labeledData[testMask].copy()


# MODEL CONFIGURATION AND TRAINING
# set path to save trained model
modelDir = Path(__file__).resolve().parent / "models"
modelDir.mkdir(exist_ok=True)

dryerModelPath = modelDir / "dryerModel.joblib"
washerModelPath = modelDir / "washerModel.joblib"
# 20 frequency bands and RMS as input for model
features = [f"band_{i}_{i+5}" for i in range(0, 100, 5)]
features.append("spectralRMS")
# Training model
X_train = trainData[features]
y_train = trainData["state"]

# Testing model
X_test = testData[features]
y_test = testData["state"]

#Split labeled training data into washer and dryer for each model
yWasher = y_train.isin(["WASHER", "BOTH"]).astype(int)
yDryer = y_train.isin(["DRYER", "BOTH"]).astype(int)

# Same for testing data
y_testWasher = y_test.isin(["WASHER", "BOTH"]).astype(int)
y_testDryer = y_test.isin(["DRYER", "BOTH"]).astype(int)

# if no model or if retraining create new model parameters, train and save
if retrainModel or not (dryerModelPath.exists() and washerModelPath.exists()):
    washerModel = DecisionTreeClassifier(
        max_depth=maxDepth,
        min_samples_leaf=minLeafSize,
        class_weight="balanced",
        random_state=42

    )

    dryerModel = DecisionTreeClassifier(
        max_depth=maxDepth,
        min_samples_leaf=minLeafSize,
        class_weight="balanced",
        random_state=42
    )

    washerModel.fit(X_train, yWasher)
    dryerModel.fit(X_train, yDryer)

    # Save new models
    joblib.dump(washerModel, washerModelPath)
    joblib.dump(dryerModel, dryerModelPath)
    print("New models trained and saved")

else:
    # Load existing model
    dryerModel = joblib.load(dryerModelPath)
    washerModel = joblib.load(washerModelPath)
    print("Existing models loaded")

# Model Parameters to check for overfitting
print("\nMODEL PARAMETERS")
print(dryerModel.get_params())
print(washerModel.get_params())

print("\nDRYER MODEL STRUCTURE")
print("Tree depth:", dryerModel.get_depth())
print("Leaf nodes:", dryerModel.get_n_leaves())
print("Total nodes:", dryerModel.tree_.node_count)
print("Number of features:", dryerModel.n_features_in_)

print("\nWASHER MODEL STRUCTURE")
print("Tree depth:", washerModel.get_depth())
print("Leaf nodes:", washerModel.get_n_leaves())
print("Total nodes:", washerModel.tree_.node_count)
print("Number of features:", washerModel.n_features_in_)

# MODEL EVALUATION******************************************************************************
washerPredictions = washerModel.predict(X_test)
dryerPredictions = dryerModel.predict(X_test)

washerAccuracy = accuracy_score(y_testWasher, washerPredictions)
dryerAccuracy = accuracy_score(y_testDryer, dryerPredictions)

print(f"\nWasher model accuracy: {washerAccuracy * 100:.2f}%")
print(f"\nDryer model accuracy: {dryerAccuracy * 100:.2f}%")

print("\nClassification reports:")

print("\nWasher:")
print(classification_report(y_testWasher, washerPredictions))

print("\nDryer:")
print(classification_report(y_testDryer, dryerPredictions))

"""
# MODEL CONFIGURATION PARAMETER OPTIMIZATION *************************************
depths = [30, 20, 15, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1]
leafSizes = [1, 2, 5, 10, 20, 30, 50, 75, 100]

modelSweepResults = []

for depth in depths:
    for leafSize in leafSizes:
        # set paramaters and train model
        sweepModel = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=42, min_samples_leaf=leafSize)
        sweepModel.fit(X_train, y_train)
        # Get accuracy score
        trainingAccuracy = sweepModel.score(X_train, y_train)
        # Generate predictions
        sweepPredictions = sweepModel.predict(X_test)
        # Check prediction accuracy
        validationAccuracy = accuracy_score(y_test, sweepPredictions)

        #generalization gap
        gap = trainingAccuracy - validationAccuracy

        # Diagnostics
        actualDepth = sweepModel.get_depth()
        leafNodes = sweepModel.get_n_leaves()
        totalNodes = sweepModel.tree_.node_count

        # Individual machine state results per model
        actualWasher = y_test.isin(["WASHER", "BOTH"])
        actualDryer = y_test.isin(["DRYER", "BOTH"])

        predictedWasher = pd.Series(sweepPredictions).isin(["WASHER", "BOTH"])
        predictedDryer = pd.Series(sweepPredictions).isin(["DRYER", "BOTH"])

        washerAccuracy = accuracy_score(actualWasher, predictedWasher)
        dryerAccuracy = accuracy_score(actualDryer, predictedDryer)

        actualBoth = y_test == "BOTH"
        predictedBoth = sweepPredictions == "BOTH"
        bothPrecision = precision_score(actualBoth, predictedBoth, zero_division=0)
        bothRecall = recall_score(actualBoth, predictedBoth, zero_division=0)
        bothF1 = f1_score(actualBoth, predictedBoth, zero_division=0)
        #bothAccuracy = accuracy_score(actualBoth, predictedBoth)

        # Add diagnostics to sweep dictionary for current depth
        modelSweepResults.append({
            "maxDepth": depth,
            "actualDepth": actualDepth,
            "minLeafSize": leafSize,
            "trainingAccuracy": trainingAccuracy * 100,
            "validationAccuracy": validationAccuracy * 100,
            "gap": gap * 100,
            "leafNodes": leafNodes,
            "totalNodes": totalNodes,
            "washerAccuracy": washerAccuracy * 100,
            "dryerAccuracy": dryerAccuracy * 100,
            "bothPrecision": bothPrecision * 100,
            "bothRecall": bothRecall * 100,
            "bothF1": bothF1 * 100
        })

# Convert to pandas dataframe
modelSweepResults = pd.DataFrame(modelSweepResults)

print("\nMODEL PARAMETER COMPARISON")

print(
    modelSweepResults.sort_values(
        "validationAccuracy", ascending=False
    ).round(2).to_string(index=False)
)
"""

# TEMPORAL SMOOTHING***************************************************8
continuous = dataset[
    dataset["time"].dt.strftime("%Y-%m-%d").isin(testDates)
].copy()

continuous = continuous.sort_values("time")

continuous["washerRaw"] = (
    washerModel.predict(continuous[features]) == 1
)
continuous["dryerRaw"] = (
    dryerModel.predict(continuous[features]) == 1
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


# COMBINED SMOOTHED MACHINE STATE****************************************************************************************
smoothedTest["smoothedPrediction"] = np.select(
    [
        smoothedTest["washerSmoothed"] & smoothedTest["dryerRaw"],
        smoothedTest["washerSmoothed"],
        smoothedTest["dryerRaw"]
    ],
    ["BOTH", "WASHER", "DRYER"],
    default="OFF"
)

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
labels = ["OFF", "DRYER", "WASHER", "BOTH"]

matrix = confusion_matrix(
    smoothedTest["state"],
    smoothedTest["smoothedPrediction"],
    labels=labels
)

print(matrix)

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
).plot(cmap="Blues")

plt.title("Smoothed Laundry Classification")
plt.show()
"""


# SIMULTANEOUS OPERATION DIAGNOSTICS***************************************
diagnostics = smoothedTest.copy()

diagnostics["bothRaw"] = (
    diagnostics["washerRaw"] &
    diagnostics["dryerRaw"]
)

diagnostics["bothSmoothed"] = (
    diagnostics["washerSmoothed"] &
    diagnostics["dryerRaw"]
)

diagnostics["date"] = diagnostics["time"].dt.strftime("%Y-%m-%d")

columns = [
    "washerRaw",
    "washerSmoothed",
    "dryerRaw",
    "bothRaw",
    "bothSmoothed"
]

print("\nDETECTION RATES BY ACTUAL STATE")
print(
    (diagnostics.groupby("state")[columns]
     .mean() * 100).round(2).to_string()
)

print("\nDETECTION RATES BY DATE AND STATE")
print(
    (diagnostics.groupby(["date", "state"])[columns]
     .mean() * 100).round(2).to_string()
)

print("\nSAMPLE COUNTS")
print(diagnostics.groupby(["date", "state"]).size())



# DEC 23 - DETECTION THROUGHOUT EACH CYCLE*********************************
dec23Both = diagnostics[
    (diagnostics["date"] == "2026-12-23") &
    (diagnostics["state"] == "BOTH")
].copy()

dec23Both["run"] = np.where(
    dec23Both["time"] <
    pd.Timestamp("2026-12-23 21:29", tz="UTC"),
    1,
    2
)

dec23Both["elapsedMinutes"] = (
    dec23Both["time"] -
    dec23Both.groupby("run")["time"].transform("min")
).dt.total_seconds() / 60

dec23Both["interval"] = (
    dec23Both["elapsedMinutes"] // 10
).astype(int) * 10

print("\nDEC 23 DETECTION BY CYCLE INTERVAL")

print(
    (dec23Both.groupby(["run", "interval"])[columns]
     .mean() * 100).round(2).to_string()
)



# DEC 23 - CONTINUOUS DETECTION ERRORS******************************************
errors = diagnostics[
    diagnostics["date"] == "2026-12-23"
].copy().sort_values("time")

errors["missedWasher"] = (
    (errors["state"] == "BOTH") &
    ~errors["washerSmoothed"]
)

errors["falseWasher"] = (
    (errors["state"] == "OFF") &
    errors["washerSmoothed"]
)

errors["group"] = (
    errors["missedWasher"].ne(errors["missedWasher"].shift()) |
    errors["falseWasher"].ne(errors["falseWasher"].shift()) |
    (errors["time"].diff() > pd.Timedelta("60s"))
).cumsum()

errorPeriods = errors[
    errors["missedWasher"] | errors["falseWasher"]
].groupby("group").agg(
    start=("time", "min"),
    end=("time", "max"),
    state=("state", "first"),
    samples=("state", "size"),
    minScore=("washerScore", "min"),
    maxScore=("washerScore", "max")
)

errorPeriods["durationMinutes"] = (
    errorPeriods["end"] - errorPeriods["start"]
).dt.total_seconds() / 60

print("\nDEC 23 CONTINUOUS ERROR PERIODS")
print(errorPeriods.round(3).to_string())