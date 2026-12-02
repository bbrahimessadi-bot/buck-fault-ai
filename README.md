# Smart Fault Detection in DC-DC Buck Converter (Embedded AI)

## Project Overview
This project implements a supervised machine learning pipeline to monitor and classify the operating conditions of a **DC-DC Buck Converter** using four electrical and thermal measurements: Output Voltage ($V_{out}$), Output Current ($I_{out}$), Output Ripple ($\Delta V_{out}$), and Temperature ($T$).

The system classifies the converter state into four categories:
- **Normal**
- **Under-voltage**
- **Overload**
- **Overheating**

## Algorithms & Methodology
1. **Data Preprocessing:** Stratified train/test split (75%/25%) and feature standardization (`StandardScaler` fitted strictly on training data to prevent data leakage).
2. **K-Nearest Neighbors (KNN):** Distance-based classification ($k=3$) using Euclidean distance.
3. **Decision Tree Classifier:** Rule-based classification (`max_depth=3`) using Gini impurity, providing high physical interpretability and ultra-low memory footprint for microcontrollers.

## How to Run
```bash
pip install -r requirements.txt
python main_project.py