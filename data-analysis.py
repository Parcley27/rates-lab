import pandas as pandas
import numpy as numpy
import matplotlib.pyplot as plot

# ============================================================================
# CONFIGURATION
# ============================================================================

# File paths
rawDataFile = 'Data.csv'  # Input: Raw sensor data
organizedFile = 'Organized Data.csv'  # Output: Organized trial data
calibratedFile = 'Calibrated Data.csv'  # Output: Calibrated to 440 ppm baseline
averagedFile = 'Average Calibrated Data.csv'  # Output: Averaged sensor data
mainGraphFile = 'CO2 Concentration over Time.png'  # Output: Main concentration graphs
rateGraphFile = 'CO2 Rate of Change over Time.png'  # Output: Rate of change graphs
avgGraphFile = 'Averaged CO2 Data.png'  # Output: Averaged data graphs
zoomGraphFile = 'Zoomed Average CO2 Data.png'  # Output: Zoomed average graphs
concRateFile = 'Concentration vs Max Rate.png'  # Output: Concentration vs max rate

# Analysis parameters
targetBaseline = 440  # ppm
sensorNames = ['Sensor 7', 'Sensor 3', 'Sensor 14']
zoomStart, zoomEnd = 600, 800

# Ignore specific sensor/concentration/trial combinations: (concentration, trialNumber, sensorName)
ignoreSensors = [
    ('15%', 2, 'Sensor 14'),
    ('10%', 2, 'Sensor 14'),
    ('20%', 1, 'Sensor 14'),
    ('10%', 1, 'Sensor 14'),
    ('Orange Juice', 1, 'Sensor 7'),
    #('Coca Cola', 1, 'Sensor 14'),
    #('Coca Cola', 1, 'Sensor 7'),
]

ignoreConcentrations = ['0%']
#ignoreConcentrations = ['0%', '2.5%', '5%', '10%', '15%', '20%'] # This one for drinks
#ignoreConcentrations = ['0%', '2.5%', '5%', '10%', '15%', '20%'] # This one for sugar only

# Concentration configurations: concentration -> [(trialName, trialNumber)]
concentrationConfigs = {
    '20%': [('20% Sugar Weight BAD', 1), ('20% Sugar Weight Good', 2)],
    '15%': [('15% Sugar Weight', 1)],
    '10%': [('10% Sugar Weight', 1), ('10% Sugar Try 2', 2)],
    '5%': [('5% Sugar Weight', 1)],
    '2.5%': [('2.5% Sugar Weight', 1)],
    '0%': [('0% Sugar', 1)],
    'Orange Juice': [('Orange Juice', 1)],
    'Coca Cola': [('Coca Cola', 1)],
    'Milk': [('Milk', 1)]
}

concentrationsOrdered = ['20%', '15%', '10%', '5%', '2.5%', '0%', 'Orange Juice', 'Coca Cola', 'Milk']

concentrationColors = {
    '20%': '#e41a1c', '15%': '#ff7f00', '10%': '#ffcc00', '5%': '#4daf4a',
    '2.5%': '#377eb8', '0%': '#984ea3', 'Orange Juice': '#ff6600',
    'Coca Cola': '#8B0000', 'Milk': '#272725'
}

concentrationNumeric = {'0%': 0.0, '2.5%': 2.5, '5%': 5.0, '10%': 10.0, '15%': 15.0, '20%': 20.0}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def shouldIgnoreSensor(concentration, trialNumber, sensorName):
    """Check if a sensor should be ignored."""

    return (concentration, trialNumber, sensorName) in ignoreSensors

def buildColumnName(concentration, trialNumber, numTrials, suffix):
    """Build column name with optional trial number."""
    base = f'{concentration} Sugar Weight'

    if numTrials > 1:
        base += f' (Trial {trialNumber})'

    return f'{base}:{suffix}'

def getGlobalRanges(df, timeCols, sensorCols, timePaddingPct=0.02, sensorPaddingPct=0.05):
    """Calculate global min/max ranges for time and sensor data."""
    timeMin, timeMax = getColumnRange(df, timeCols)
    sensorMin, sensorMax = getColumnRange(df, sensorCols)
    timePad = (timeMax - timeMin) * timePaddingPct
    sensorPad = (sensorMax - sensorMin) * sensorPaddingPct

    return (timeMin, timeMax, timePad), (sensorMin, sensorMax, sensorPad)

def getColumnRange(df, columns):
    """Get min and max values across multiple columns."""
    vals = [df[col].dropna() for col in columns if col in df.columns]

    if not vals:
        return 0, 1
    
    allVals = pandas.concat(vals)
    return allVals.min(), allVals.max()

def setupAxis(ax, xlabel, ylabel, title, xlim, ylim, baseline=None):
    """Configure axis with common settings."""
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='upper left', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if baseline is not None:
        ax.axhline(y=baseline, color='red', linestyle=':', linewidth=1, alpha=0.5)

def printHeader(title):
    """Print formatted section header."""
    print(f"\n{'='*70}\n{title}\n{'='*70}")

# ============================================================================
# STEP 1: ORGANIZE RAW DATA
# ============================================================================

printHeader("ORGANIZING BASELINE DATA")
dfRaw = pandas.read_csv(rawDataFile)
print(f"Found {len(dfRaw.columns)} columns in raw data")

# Collect all column data and track lengths
outputData = {}
columnLengths = {}

for concentration in concentrationsOrdered:
    print(f"\n{concentration} Sugar Weight:")
    trials = concentrationConfigs[concentration]

    for trialName, trialNumber in trials:
        timeColOrig = f'{trialName}:Time(s)'
        if timeColOrig not in dfRaw.columns:
            print(f"  Warning: '{trialName}' not found, skipping...")
            continue

        newTimeCol = buildColumnName(concentration, trialNumber, len(trials), 'Time(s)')
        outputData[newTimeCol] = dfRaw[timeColOrig]
        columnLengths[newTimeCol] = dfRaw[timeColOrig].notna().sum()
        print(f"  Added: {trialName} as Trial {trialNumber}")

        sensorsAdded = 0
        for sensor in sensorNames:
            sensorColOrig = f'{trialName}:{sensor}(ppm)'
            if sensorColOrig in dfRaw.columns:
                newSensorCol = buildColumnName(concentration, trialNumber, len(trials), f'{sensor}(ppm)')
                outputData[newSensorCol] = dfRaw[sensorColOrig]
                columnLengths[newSensorCol] = dfRaw[sensorColOrig].notna().sum()

                sensorsAdded += 1
        print(f"    - {sensorsAdded} sensors added")

# Find the maximum length across all columns
maxLength = max(len(dfRaw[col]) for col in dfRaw.columns if any(col.startswith(trial[0]) for concTrials in concentrationConfigs.values() for trial in concTrials))

# Pad all columns to the same length with NaN
paddedOutput = {}
for colName, colData in outputData.items():
    padded = pandas.Series([numpy.nan] * maxLength)
    padded.iloc[:len(colData)] = colData.values
    paddedOutput[colName] = padded

dfOutput = pandas.DataFrame(paddedOutput)
dfOutput.to_csv(organizedFile, index=False)
print(f"\nBaseline data saved to '{organizedFile}'")
print(f"Output: {len(dfOutput.columns)} columns, {len(dfOutput)} rows (padded to {maxLength})")

# ============================================================================
# STEP 2: CALIBRATE DATA
# ============================================================================

printHeader("CALIBRATION - Scaling to 440 ppm baseline")
dfBaseline = pandas.read_csv(organizedFile)
dfCalibrated = dfBaseline.copy()
sensorColumns = [col for col in dfBaseline.columns if 'Sensor' in col]

print(f"Calibrating {len(sensorColumns)} sensor columns to {targetBaseline} ppm\n")

for col in sensorColumns:
    firstValues = dfBaseline[col].dropna().head(5)

    if len(firstValues) == 0:
        continue

    baselineAvg = firstValues.mean()
    scaleFactor = targetBaseline / baselineAvg if baselineAvg != 0 else 1.0
    dfCalibrated[col] = dfBaseline[col] * scaleFactor

    print(f"{col}: {baselineAvg:.2f} → {scaleFactor:.4f}x → {dfCalibrated[col].dropna().head(5).mean():.2f} ppm")

dfCalibrated.to_csv(calibratedFile, index=False)
print(f"\nCalibrated data saved to '{calibratedFile}'")

# ============================================================================
# STEP 3: GENERATE MAIN GRAPHS
# ============================================================================

printHeader("GENERATING GRAPHS")
dfPlot = pandas.read_csv(calibratedFile)

allTimeCols = [col for col in dfPlot.columns if 'Time(s)' in col]
allSensorCols = [col for col in dfPlot.columns if 'Sensor' in col]
(timeMin, timeMax, timePad), (co2Min, co2Max, co2Pad) = getGlobalRanges(dfPlot, allTimeCols, allSensorCols)

print(f"Global ranges - Time: {timeMin:.1f}s to {timeMax:.1f}s, CO₂: {co2Min:.1f} to {co2Max:.1f} ppm\n")

concentrationsToPlot = [c for c in concentrationsOrdered if c not in ignoreConcentrations]
fig, axes = plot.subplots(len(concentrationsToPlot), 1, figsize=(14, 5 * len(concentrationsToPlot)))
fig.suptitle('CO₂ Concentration vs Time - Calibrated Data (All Trials)', fontsize=16, y=0.995)

for idx, concentration in enumerate(concentrationsToPlot):
    ax = axes[idx]
    trials = concentrationConfigs[concentration]
    sensorsPlotted, sensorsIgnored = 0, 0

    for trialName, trialNumber in trials:
        timeCol = buildColumnName(concentration, trialNumber, len(trials), 'Time(s)')

        if timeCol not in dfPlot.columns:
            continue

        for sensor in sensorNames:
            if shouldIgnoreSensor(concentration, trialNumber, sensor):
                sensorsIgnored += 1
                continue

            sensorCol = buildColumnName(concentration, trialNumber, len(trials), f'{sensor}(ppm)')
            if sensorCol in dfPlot.columns:
                mask = dfPlot[timeCol].notna() & dfPlot[sensorCol].notna()

                if mask.sum() > 0:
                    label = f'{sensor} (Trial {trialNumber})' if len(trials) > 1 else sensor
                    ax.plot(dfPlot.loc[mask, timeCol], dfPlot.loc[mask, sensorCol],
                           '-', label=label, linewidth=2, alpha=0.7)
                    
                    sensorsPlotted += 1

    setupAxis(ax, 'Time (s)', 'CO₂ Concentration (ppm)', f'{concentration} Sugar Weight',
               (0, 1200), (co2Min - co2Pad, co2Max + co2Pad), targetBaseline)
    
    print(f"  {concentration}: {sensorsPlotted} sensors plotted" +
          (f", {sensorsIgnored} ignored" if sensorsIgnored else ""))

plot.tight_layout()
plot.savefig(mainGraphFile, dpi=300, bbox_inches='tight')
print(f"\nGraph saved to '{mainGraphFile}'")

# ============================================================================
# STEP 4: GENERATE RATE OF CHANGE GRAPHS
# ============================================================================

printHeader("GENERATING RATE OF CHANGE GRAPHS")
rateData = {}
allRateVals = []

for concentration in concentrationsOrdered:
    for trialName, trialNumber in concentrationConfigs[concentration]:
        timeCol = buildColumnName(concentration, trialNumber, len(concentrationConfigs[concentration]), 'Time(s)')

        if timeCol not in dfPlot.columns:
            continue

        for sensor in sensorNames:
            if shouldIgnoreSensor(concentration, trialNumber, sensor):
                continue

            sensorCol = buildColumnName(concentration, trialNumber, len(concentrationConfigs[concentration]), f'{sensor}(ppm)')
            if sensorCol in dfPlot.columns:
                mask = dfPlot[timeCol].notna() & dfPlot[sensorCol].notna()

                if mask.sum() > 1:
                    timeVals = dfPlot.loc[mask, timeCol].values
                    co2Vals = dfPlot.loc[mask, sensorCol].values
                    rateVals = numpy.gradient(co2Vals, timeVals)
                    rateData[(concentration, trialNumber, sensor)] = {'time': timeVals, 'rate': rateVals}
                    allRateVals.extend(rateVals)

rateMin, rateMax = numpy.min(allRateVals) if allRateVals else 0, numpy.max(allRateVals) if allRateVals else 1
ratePad = (rateMax - rateMin) * 0.05
print(f"Global rate range: {rateMin:.2f} to {rateMax:.2f} ppm/s\n")

fig2, axes2 = plot.subplots(len(concentrationsToPlot), 1, figsize=(14, 5 * len(concentrationsToPlot)))
fig2.suptitle('Rate of CO₂ Change vs Time - Calibrated Data (All Trials)', fontsize=16, y=0.995)

for idx, concentration in enumerate(concentrationsToPlot):
    ax = axes2[idx]
    trials = concentrationConfigs[concentration]
    sensorsPlotted, sensorsIgnored = 0, 0

    for trialName, trialNumber in trials:
        for sensor in sensorNames:
            if shouldIgnoreSensor(concentration, trialNumber, sensor):
                sensorsIgnored += 1

                continue

            key = (concentration, trialNumber, sensor)

            if key in rateData:
                label = f'{sensor} (Trial {trialNumber})' if len(trials) > 1 else sensor
                ax.plot(rateData[key]['time'], rateData[key]['rate'], '-', label=label, linewidth=2, alpha=0.7)
                sensorsPlotted += 1

    setupAxis(ax, 'Time (s)', 'Rate of CO₂ Change (ppm/s)', f'{concentration} Sugar Weight',
               (0, 1200), (rateMin - ratePad, rateMax + ratePad))
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)

    print(f"  {concentration}: {sensorsPlotted} sensors plotted" +
          (f", {sensorsIgnored} ignored" if sensorsIgnored else ""))

plot.tight_layout()
plot.savefig(rateGraphFile, dpi=300, bbox_inches='tight')
print(f"\nRate graph saved to '{rateGraphFile}'")

# ============================================================================
# STEP 5: CALCULATE AVERAGES
# ============================================================================

printHeader("CALCULATING AVERAGES ACROSS SENSORS")
averagedData = {}

for concentration in concentrationsOrdered:
    if concentration in ignoreConcentrations:
        continue

    print(f"\n{concentration} Sugar Weight:")
    allSensorData, commonTime = [], None

    for trialName, trialNumber in concentrationConfigs[concentration]:
        timeCol = buildColumnName(concentration, trialNumber, len(concentrationConfigs[concentration]), 'Time(s)')
        if timeCol not in dfPlot.columns:
            continue

        # First pass: set commonTime from the time column if not already set
        if commonTime is None:
            commonTime = dfPlot[timeCol].dropna().values

        for sensor in sensorNames:
            if shouldIgnoreSensor(concentration, trialNumber, sensor):
                continue

            sensorCol = buildColumnName(concentration, trialNumber, len(concentrationConfigs[concentration]), f'{sensor}(ppm)')
            if sensorCol in dfPlot.columns:
                # Use mask to align time and sensor data where both are non-null
                mask = dfPlot[timeCol].notna() & dfPlot[sensorCol].notna()
                sensorData = dfPlot.loc[mask, sensorCol].values

                if len(sensorData) == len(commonTime):
                    allSensorData.append(sensorData)

    if allSensorData and commonTime is not None:
        avgCo2 = numpy.mean(numpy.array(allSensorData), axis=0)
        avgRate = numpy.gradient(avgCo2, commonTime)
        averagedData[concentration] = {'time': commonTime, 'co2': avgCo2, 'rate': avgRate}
        print(f"  Averaged {len(allSensorData)} sensors, {len(commonTime)} data points")

    else:
        print(f"  No valid sensor data found")

# Save averaged data
maxLen = max(len(data['time']) for data in averagedData.values()) if averagedData else 0
paddedOutput = {}
for concentration in concentrationsOrdered:
    if concentration in averagedData:
        data = averagedData[concentration]

        for suffix, arrayKey in [('Time(s)', 'time'), ('Average CO2(ppm)', 'co2'), ('Average Rate(ppm/s)', 'rate')]:
            padded = numpy.full(maxLen, numpy.nan)
            padded[:len(data[arrayKey])] = data[arrayKey]
            paddedOutput[f'{concentration} Sugar Weight:{suffix}'] = padded

pandas.DataFrame(paddedOutput).to_csv(averagedFile, index=False)
print(f"\n{averagedFile} saved")

# ============================================================================
# STEP 6: GENERATE AVERAGE GRAPHS
# ============================================================================

printHeader("GENERATING AVERAGE GRAPHS")

# Calculate ranges manually to avoid DataFrame length issues
avgCo2Min, avgCo2Max = float('inf'), float('-inf')
avgRateMin, avgRateMax = float('inf'), float('-inf')
for data in averagedData.values():
    avgCo2Min = min(avgCo2Min, numpy.min(data['co2']))
    avgCo2Max = max(avgCo2Max, numpy.max(data['co2']))
    avgRateMin = min(avgRateMin, numpy.min(data['rate']))
    avgRateMax = max(avgRateMax, numpy.max(data['rate']))

avgCo2Range = (avgCo2Min, avgCo2Max)
avgRateRange = (avgRateMin, avgRateMax)
avgCo2Pad = (avgCo2Range[1] - avgCo2Range[0]) * 0.05
avgRatePad = (avgRateRange[1] - avgRateRange[0]) * 0.05

print(f"Ranges - Time: {timeMin:.1f}-{timeMax:.1f}s, CO₂: {avgCo2Range[0]:.1f}-{avgCo2Range[1]:.1f} ppm, "
      f"Rate: {avgRateRange[0]:.2f}-{avgRateRange[1]:.2f} ppm/s\n")

fig3, (axCo2, axRate) = plot.subplots(2, 1, figsize=(14, 12))
fig3.suptitle('Average CO₂ Data for all Tested Drinks', fontsize=16, y=0.995)

for concentration in concentrationsToPlot:
    if concentration in averagedData:
        data = averagedData[concentration]
        color = concentrationColors.get(concentration, 'black')
        axCo2.plot(data['time'], data['co2'], '-', label=f'{concentration}',
                   color=color, linewidth=2.5, alpha=0.8)
        axRate.plot(data['time'], data['rate'], '-', label=f'{concentration}',
                    color=color, linewidth=2.5, alpha=0.8)

setupAxis(axCo2, 'Time (s)', 'Average CO₂ Concentration (ppm)', 'Average CO₂ Concentration vs Time',
           (0, 1200), (avgCo2Range[0] - avgCo2Pad, avgCo2Range[1] + avgCo2Pad), targetBaseline)
setupAxis(axRate, 'Time (s)', 'Average Rate of CO₂ Change (ppm/s)', 'Average Rate of CO₂ Change vs Time',
           (0, 1200), (avgRateRange[0] - avgRatePad, avgRateRange[1] + avgRatePad))
axRate.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
axCo2.legend(fontsize=10)
axRate.legend(fontsize=10)

plot.tight_layout()
plot.savefig(avgGraphFile, dpi=300, bbox_inches='tight')
print(f"Average graphs saved to '{avgGraphFile}'")

# ============================================================================
# STEP 7: GENERATE ZOOMED AVERAGE GRAPHS
# ============================================================================

printHeader(f"GENERATING ZOOMED AVERAGE GRAPHS ({zoomStart}-{zoomEnd}s)")

zoomRanges = {'co2': [float('inf'), float('-inf')], 'rate': [float('inf'), float('-inf')]}
for concentration in concentrationsToPlot:
    if concentration in averagedData:
        data = averagedData[concentration]
        mask = (data['time'] >= zoomStart) & (data['time'] <= zoomEnd)

        if mask.sum() > 0:
            zoomRanges['co2'] = [min(zoomRanges['co2'][0], data['co2'][mask].min()),
                                 max(zoomRanges['co2'][1], data['co2'][mask].max())]
            zoomRanges['rate'] = [min(zoomRanges['rate'][0], data['rate'][mask].min()),
                                  max(zoomRanges['rate'][1], data['rate'][mask].max())]

zoomCo2Pad = (zoomRanges['co2'][1] - zoomRanges['co2'][0]) * 0.05 or 10
zoomRatePad = (zoomRanges['rate'][1] - zoomRanges['rate'][0]) * 0.05 or 0.1

print(f"Zoomed ranges - CO₂: {zoomRanges['co2'][0]:.1f}-{zoomRanges['co2'][1]:.1f} ppm, "
      f"Rate: {zoomRanges['rate'][0]:.2f}-{zoomRanges['rate'][1]:.2f} ppm/s\n")

fig4, (axCo2Zoom, axRateZoom) = plot.subplots(2, 1, figsize=(14, 12))
fig4.suptitle(f'Average CO₂ Data Across All Sensors (Zoomed: {zoomStart}-{zoomEnd}s)', fontsize=16, y=0.995)

maxPoints = []
for concentration in concentrationsToPlot:
    if concentration in averagedData:
        data = averagedData[concentration]
        mask = (data['time'] >= zoomStart) & (data['time'] <= zoomEnd)

        if mask.sum() > 0:
            color = concentrationColors.get(concentration, 'black')
            timeZoom, co2Zoom, rateZoom = data['time'][mask], data['co2'][mask], data['rate'][mask]

            axCo2Zoom.plot(timeZoom, co2Zoom, '-', label=f'{concentration} Sugar Weight',
                           color=color, linewidth=2.5, alpha=0.8)
            axRateZoom.plot(timeZoom, rateZoom, '-', label=f'{concentration} Sugar Weight',
                            color=color, linewidth=2.5, alpha=0.8)

            maxIdx = numpy.argmax(rateZoom)
            maxTime, maxRate = timeZoom[maxIdx], rateZoom[maxIdx]
            axRateZoom.plot(maxTime, maxRate, 'o', color=color, markersize=8,
                            markeredgecolor='black', markeredgewidth=1.5, zorder=5)
            axRateZoom.annotate(f'{concentration}\nMax: {maxRate:.2f} ppm/s\n@ {maxTime:.0f}s',
                                xy=(maxTime, maxRate), xytext=(10, 10), textcoords='offset points',
                                fontsize=9, color=color, bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                                edgecolor=color, alpha=0.8), arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
            maxPoints.append((concentration, maxTime, maxRate))
            print(f"  {concentration}: Max rate = {maxRate:.2f} ppm/s at {maxTime:.0f}s")

setupAxis(axCo2Zoom, 'Time (s)', 'Average CO₂ Concentration (ppm)', 'Average CO₂ Concentration vs Time',
           (zoomStart, zoomEnd), (zoomRanges['co2'][0] - zoomCo2Pad, zoomRanges['co2'][1] + zoomCo2Pad), targetBaseline)
setupAxis(axRateZoom, 'Time (s)', 'Average Rate of CO₂ Change (ppm/s)', 'Average Rate of CO₂ Change vs Time',
           (zoomStart, zoomEnd), (zoomRanges['rate'][0] - zoomRatePad, zoomRanges['rate'][1] + zoomRatePad))
axRateZoom.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
axCo2Zoom.legend(fontsize=10)
axRateZoom.legend(fontsize=10)

plot.tight_layout()
plot.savefig(zoomGraphFile, dpi=300, bbox_inches='tight')
print(f"\nZoomed graphs saved to '{zoomGraphFile}'")

# ============================================================================
# STEP 8: GENERATE CONCENTRATION vs MAX RATE GRAPH WITH QUADRATIC FIT
# ============================================================================

printHeader("GENERATING CONCENTRATION vs MAX RATE GRAPH")

xData, yData, labels, drinkData = [], [], [], {}
for conc, maxTime, maxRate in maxPoints:
    if conc in ['Orange Juice', 'Coca Cola', 'Milk']:
        drinkData[conc] = (maxTime, maxRate)
        print(f"\n{conc}: {maxRate:.2f} ppm/s at {maxTime:.0f}s")

    elif conc in concentrationNumeric and conc not in ignoreConcentrations:
        xData.append(concentrationNumeric[conc])
        yData.append(maxRate)
        labels.append(conc)

xData, yData = numpy.array(xData), numpy.array(yData)
sortIdx = numpy.argsort(xData)
xData, yData, labels = xData[sortIdx], yData[sortIdx], [labels[i] for i in sortIdx]

print(f"\nData points for curve fitting:")
for x, y, label in zip(xData, yData, labels):
    print(f"  {label}: {y:.2f} ppm/s")

coeffs = numpy.polyfit(xData, yData, 2)
poly = numpy.poly1d(coeffs)
rSquared = 1 - (numpy.sum((yData - poly(xData))**2) / numpy.sum((yData - numpy.mean(yData))**2))
print(f"\nQuadratic fit: y = {coeffs[0]:.4f}x² + {coeffs[1]:.4f}x + {coeffs[2]:.4f}\nR² = {rSquared:.4f}")

xSmooth = numpy.linspace(xData.min(), xData.max(), 100)
ySmooth = poly(xSmooth)

fig5, ax = plot.subplots(1, 1, figsize=(10, 8))
fig5.suptitle(f'Sugar Concentration vs Maximum Rate of CO₂ Change', fontsize=14, y=0.98)

ax.plot(xSmooth, ySmooth, '-', color='navy', linewidth=2.5,
       label=f'Quadratic Fit (R² = {rSquared:.4f})', alpha=0.7, zorder=3)

labelsBelow = ['2.5%', '10%', '15%', '20%']
for x, y, label in zip(xData, yData, labels):
    color = concentrationColors.get(label, 'black')
    ax.plot(x, y, 'o', color=color, markersize=10, markeredgecolor='black', markeredgewidth=1.5,
           label=f'{label} Sugar', zorder=5)
    yOffset = -30 if label in labelsBelow else 15
    ax.annotate(f'{label}\n{y:.2f} ppm/s', xy=(x, y), xytext=(0, yOffset), textcoords='offset points',
               fontsize=9, ha='center', bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
               edgecolor=color, alpha=1.0))

yMaxForLimit = yData.max()
for drinkName, (drinkTime, drinkRate) in drinkData.items():
    a, b, c = coeffs
    discriminant = b**2 - 4*a*(c - drinkRate)
    if discriminant >= 0:
        xEst = (-b + numpy.sqrt(discriminant)) / (2*a)
        xEstAlt = (-b - numpy.sqrt(discriminant)) / (2*a)
        xEst = xEst if 2.5 <= xEst <= 20 else (xEstAlt if 2.5 <= xEstAlt <= 20 else
                (xEst if abs(xEst - 10) < abs(xEstAlt - 10) else xEstAlt))

        print(f"\nEstimated sugar for {drinkName}: {xEst:.2f}% (matching {drinkRate:.2f} ppm/s)")

        drinkColor = concentrationColors.get(drinkName, '#ff6600')
        ax.plot(xEst, drinkRate, 's', color=drinkColor, markersize=12, markeredgecolor='black',
               markeredgewidth=1.5, label=f'{drinkName} (estimated)', zorder=6)
        ax.plot([0, xEst], [drinkRate, drinkRate], '--', color=drinkColor, linewidth=1.5, alpha=0.6, zorder=2)
        ax.plot([xEst, xEst], [0, drinkRate], '--', color=drinkColor, linewidth=1.5, alpha=0.6, zorder=2)
        ax.annotate(f'{drinkName}\n{drinkRate:.2f} ppm/s\n≈ {xEst:.2f}% sugar', xy=(xEst, drinkRate),
                   xytext=(-80, 25), textcoords='offset points', fontsize=9, ha='left',
                   bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=drinkColor, alpha=1.0),
                   arrowprops=dict(arrowstyle='-', connectionstyle='arc3,rad=-0.2', color=drinkColor, lw=1.5))
        yMaxForLimit = max(yMaxForLimit, drinkRate)
        
    else:
        print(f"\nWarning: Cannot estimate sugar for {drinkName} - rate outside curve range")

ax.text(0.05, 0.95, f'y = {coeffs[0]:.4f}x² + {coeffs[1]:.4f}x + {coeffs[2]:.4f}\nR² = {rSquared:.4f}',
       transform=ax.transAxes, fontsize=11, verticalalignment='top',
       bbox=dict(boxstyle='round,pad=0.8', facecolor='white', edgecolor='navy', alpha=0.9, linewidth=2))

ax.set_xlabel('Sugar Concentration (%)', fontsize=12)
ax.set_ylabel('Maximum Rate of CO₂ Change (ppm/s)', fontsize=12)
ax.set_title('Maximum CO₂ Production Rate vs Sugar Concentration', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.grid(True, alpha=0.3)

xPadding = (xData.max() - xData.min()) * 0.1
yPadding = (yMaxForLimit - yData.min()) * 0.1
ax.set_xlim(xData.min() - xPadding, xData.max() + xPadding)
ax.set_ylim(0, yMaxForLimit + yPadding)

plot.tight_layout()
plot.savefig(concRateFile, dpi=300, bbox_inches='tight')
print(f"\nConcentration vs max rate graph saved to '{concRateFile}'")
print("="*70)
