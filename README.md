# Eye Blink Rate Analysis Using Computer Vision

## Overview

This project measures and compares the average eye blinking rate under two different visual conditions:

- 🎬 Watching a movie (1-minute video samples)
- 📄 Reading a document (1-page samples)

The goal is to estimate blinking frequency (blinks per second) and analyze how cognitive load affects blink behavior.

---

## Methodology

This project uses:

- OpenCV for video capture
- MediaPipe Face Mesh for facial landmark detection
- Eye Aspect Ratio (EAR) for blink detection

### Eye Aspect Ratio (EAR)

Blink detection is based on the Eye Aspect Ratio (EAR), computed using facial landmark distances around the eyes:

\[
EAR = \frac{vertical\ eye\ distances}{horizontal\ eye\ distance}
\]

When eyes close during a blink, the vertical distance decreases significantly, causing the EAR value to drop below a threshold.

A blink is counted when:
- EAR falls below a predefined threshold
- The eye remains closed for a minimum number of frames
- A debounce mechanism prevents double-counting

---

## Experimental Setup

Two modes were implemented:

### 🎬 Movie Mode
- Fixed duration (e.g., 60 seconds)
- Automatically stops after duration

### 📄 Document Mode
- Runs while reading a page
- Stops manually (press `q`)
- Calculates blink rate based on actual reading time

---

## Output

For each trial, the script records:

- Total time (seconds)
- Total number of blinks
- Blink rate (blinks per second)

Multiple trials can be aggregated to compute:

- Mean blink rate
- Standard deviation
- Minimum and maximum values

---

## Example Results

Two trials were conducted for each condition (movie and document).

### Per-Trial Results

| File        | Mode  | Time (sec) | Blinks | Blinks/sec |
|-------------|--------|------------|--------|-------------|
| doc2.csv    | doc    | 73.67      | 6      | 0.0814      |
| doc3.csv    | doc    | 74.43      | 7      | 0.0940      |
| movie1.csv  | movie  | 60.02      | 6      | 0.0999      |
| movie2.csv  | movie  | 60.03      | 5      | 0.0833      |

---

### Aggregate Statistics (Blinks per Second)

| Mode  | Trials | Mean  | Std Dev | Min   | Max   |
|--------|--------|--------|---------|--------|--------|
| Document | 2 | 0.0877 | 0.0089 | 0.0814 | 0.0940 |
| Movie    | 2 | 0.0916 | 0.0118 | 0.0833 | 0.1000 |

---

### Aggregate Statistics (Blinks per Minute)

| Mode  | Mean | Std Dev | Min | Max |
|--------|--------|---------|--------|--------|
| Document | 5.26 | 0.53 | 4.89 | 5.64 |
| Movie    | 5.50 | 0.71 | 5.00 | 6.00 |

---

### Interpretation

Across two trials per condition, the average blink rate during movie watching (0.0916 blinks/sec) was slightly higher than during document reading (0.0877 blinks/sec).  

---

## Installation

Install required dependencies:

```bash
pip install opencv-python mediapipe==0.10.9 numpy pandas
