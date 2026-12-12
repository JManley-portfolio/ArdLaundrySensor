import pandas as pd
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


# MODEL EVALUATION
predictions = model.predict(X_test)

# calculate prediction accuracy with testing data
accuracy = accuracy_score(y_test, predictions)

print(f"Model accuracy: {accuracy * 100:.2f}%")

print(classification_report(y_test, predictions))

# Confusion Matrix for Model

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


# ACTUAL VS. PREDICTED MACHINE STATE
results = testData.copy()
results["predicted"] = predictions

results = results.sort_values("time")

# MODEL DIAGNOSTICS
results["correct"] = results["state"] == results["predicted"]
results["date"] = results["time"].dt.strftime("%Y-%m-%d")

print("\nTraining accuracy:")
print(model.score(X_train, y_train) * 100)

print("\nAccuracy by date:")
print(results.groupby("date")["correct"].mean() * 100)

print("\nAccuracy by date and state:")
print(
    results.groupby(["date", "state"])["correct"]
    .agg(["count", "mean"])
    .assign(mean=lambda x: x["mean"] * 100)
    .round(2)
)

print("\nSpectral RMS by actual and predicted state:")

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
        bins=40,
        alpha=0.4,
        density=True,
        label=f"{actual} -> {predicted}"
    )

plt.xlabel("Spectral RMS")
plt.ylabel("Density")
plt.title("Washer Classification Errors")
plt.legend()
plt.grid(alpha=0.3)
"""
# Map states and visualize predictions vs actual
stateMap = {
    "OFF": 0,
    "DRYER": 1,
    "WASHER": 2,
    "BOTH": 3
}

plt.figure(figsize=(16, 6))

plt.scatter(
    results["time"],
    results["state"].map(stateMap),
    label="Actual",
    s=12,
    alpha=0.6
)

plt.scatter(
    results["time"],
    results["predicted"].map(stateMap) + 0.15,
    label="Predicted",
    s=8,
    alpha=0.6
)

plt.yticks(
    [0, 1, 2, 3],
    ["OFF", "DRYER", "WASHER", "BOTH"]
)

plt.xlabel("Time (UTC)")
plt.ylabel("Machine state")
plt.title("Actual vs Predicted Machine State")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
"""