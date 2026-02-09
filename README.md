# 🏥 Breast Cancer Prediction System

A sophisticated machine learning application built with **Streamlit** that uses a deep neural network to predict whether breast tissue samples are benign or malignant based on cellular characteristics.

![Streamlit](https://img.shields.io/badge/Streamlit-1.51.0-FF4B4B?style=flat-square&logo=streamlit)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20.0-FF6F00?style=flat-square&logo=tensorflow)
![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python)
![License](https://img.shields.io/badge/License-Educational-green?style=flat-square)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Single Prediction](#single-prediction)
  - [Batch Prediction](#batch-prediction)
- [Model Details](#model-details)
- [Feature Categories](#feature-categories)
- [Technology Stack](#technology-stack)
- [Screenshots](#screenshots)
- [Disclaimer](#disclaimer)
- [Contributing](#contributing)

---

## 🎯 Overview

This application provides an intuitive, user-friendly interface for predicting breast cancer tissue classification using a trained Deep Neural Network (Multi-Layer Perceptron). The system analyzes 30 cellular characteristics derived from digitized images of breast tissue samples and provides probability scores for benign vs. malignant classification.

**Key Capabilities:**
- Real-time single sample predictions
- Batch processing of multiple samples via CSV upload
- Interactive feature visualizations
- Detailed probability scales and confidence metrics
- Download results for further analysis

---

## ✨ Features

### 🔬 Single Prediction Mode
- Enter values for individual tissue samples
- Organized input interface with expandable feature categories
- Interactive arrow-based navigation (➡️)
- Real-time prediction with confidence scoring
- Horizontal probability scale visualization
- Category-specific feature charts
- Celebration animation for benign predictions

### 📊 Batch Prediction Mode
- Upload CSV files with multiple samples
- Process hundreds of samples simultaneously
- Display input data preview
- Generate comprehensive results table
- Statistics dashboard (Total, Benign, Malignant counts)
- Prediction distribution charts
- Confidence score histogram
- Download results as CSV for external analysis

### 📈 Advanced Visualizations
- **Probability Scale:** Stacked horizontal bar chart showing Benign vs Malignant percentages
- **Feature Comparison:** Individual category visualizations with color-coded bars
- **Distribution Charts:** Bar charts showing prediction counts
- **Confidence Analysis:** Histogram of confidence score distribution

### 🎨 User Interface
- Responsive design optimized for desktop and tablet
- Dark/Light mode compatibility
- Color-coded predictions (Green for Benign, Red for Malignant)
- Smooth hover effects and transitions
- Accessibility-friendly typography

---

## 📁 Project Structure

```
Breast_cancer/
├── app.py                  # Main Streamlit application
├── best_mlp.keras         # Pre-trained deep neural network model
├── scaler.joblib          # StandardScaler for feature normalization
├── requirements.txt       # Python package dependencies
├── README.md             # This file
├── venv/                 # Virtual environment (optional)
└── .gitignore           # Git ignore file (optional)
```

### File Descriptions

| File | Purpose |
|------|---------|
| **app.py** | Complete Streamlit application with UI, prediction logic, and visualizations |
| **best_mlp.keras** | Trained TensorFlow Keras model for binary classification |
| **scaler.joblib** | Pre-fitted StandardScaler for normalizing input features |
| **requirements.txt** | List of Python package dependencies with versions |

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- 2GB disk space (for TensorFlow)

### Step 1: Clone or Download the Project
```bash
cd path/to/Breast_cancer
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

---

## 📖 Usage

### Single Prediction

1. **Navigate** to "Single Prediction" from the sidebar menu
2. **Expand** each feature category (Mean, Error, Worst) using the arrow icons
3. **Enter values** for all 30 cellular features
   - Use realistic values from tissue analysis
   - Default: 0.0 (can be adjusted)
   - Format: Decimal numbers (e.g., 14.97, 23.45)
4. **Click** the "🎯 Predict" button
5. **View Results:**
   - Probability scale showing prediction confidence
   - Benign/Malignant prediction with percentage
   - Feature visualization charts by category

#### Example Input Values
For reference, typical values range:
- Mean Radius: 6-30
- Mean Texture: 9-40
- Mean Perimeter: 40-190
- Mean Area: 140-2500

### Batch Prediction

1. **Navigate** to "Batch Prediction" from the sidebar menu
2. **Prepare CSV file** with 30 feature columns (see Format Requirements below)
3. **Upload** the CSV file using the file uploader
4. **Review** the input data preview
5. **Click** the "🚀 Process Batch" button
6. **Analyze Results:**
   - Full results table with predictions and probabilities
   - Statistics dashboard
   - Prediction distribution chart
   - Confidence score histogram
7. **Download** results as CSV for further analysis

#### CSV Format Requirements

Your CSV file must contain these 30 columns (in any order):

**Mean Features (10):**
- mean radius
- mean texture
- mean perimeter
- mean area
- mean smoothness
- mean compactness
- mean concavity
- mean concave points
- mean symmetry
- mean fractal dimension

**Error Features (10):**
- radius error
- texture error
- perimeter error
- area error
- smoothness error
- compactness error
- concavity error
- concave points error
- symmetry error
- fractal dimension error

**Worst Features (10):**
- worst radius
- worst texture
- worst perimeter
- worst area
- worst smoothness
- worst compactness
- worst concavity
- worst concave points
- worst symmetry
- worst fractal dimension

#### Example CSV Structure
```
mean radius,mean texture,mean perimeter,...,worst fractal dimension
13.54,15.7,87.0,...,0.198
19.81,22.6,130.0,...,0.206
```

---

## 🤖 Model Details

### Model Architecture
- **Type:** Deep Neural Network (Multi-Layer Perceptron)
- **Framework:** TensorFlow 2.20.0 / Keras
- **Input:** 30 normalized features
- **Output:** Binary classification (Benign/Malignant)
- **Activation:** ReLU (hidden layers), Sigmoid (output)

### Data Preprocessing
- **Scaler:** StandardScaler (Zero mean, unit variance)
- **Purpose:** Normalize features to similar ranges for optimal NN performance
- **Saved Model:** `scaler.joblib` (loaded automatically)

### Training Details
- **Dataset:** Breast Cancer Wisconsin (Diagnostic)
- **Training Size:** 569 samples
- **Feature Selection:** 30 computed from digitized images
- **Target Variable:** 
  - 0 = Malignant
  - 1 = Benign

### Performance Metrics
The model achieves high accuracy on the breast cancer dataset with:
- Binary crossentropy loss function
- Adam optimizer
- Appropriate regularization techniques

---

## 📊 Feature Categories

### Mean Features (10)
Basic statistical measurements of the cell nuclei computed from the original tissue sample.
- **Radius:** Mean distance from center to perimeter
- **Texture:** Standard deviation of gray-scale values
- **Perimeter:** Mean size of outer contour
- **Area:** Mean size of outer contour
- **Smoothness:** Local variation in radius lengths
- **Compactness:** Perimeter² / Area - 1.0
- **Concavity:** Severity of concave portions of contour
- **Concave Points:** Number of concave portions of contour
- **Symmetry:** Symmetry of the nucleus
- **Fractal Dimension:** Coastline approximation - 1

### Error Features (10)
Standard error of mean features - measures variability in the measurements.
- Calculated for each of the 10 mean features
- Indicates measurement reliability
- Higher values suggest more variation

### Worst Features (10)
Largest (worst) values of the mean features.
- **Purpose:** Captures most extreme abnormalities
- **Importance:** Often the most predictive features
- Computed for each of the 10 mean features
- Useful for identifying significant deviations

---

## 🛠️ Technology Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| **Python** | 3.8+ | Programming language |
| **Streamlit** | 1.51.0 | Web application framework |
| **TensorFlow** | 2.20.0 | Deep learning framework |
| **Keras** | 3.13.2 | Neural network API |
| **Pandas** | 2.2.3 | Data manipulation |
| **NumPy** | 1.26.4 | Numerical computing |
| **Scikit-learn** | 1.4.2 | ML utilities & preprocessing |
| **Plotly** | 5.22.0 | Interactive visualizations |
| **Joblib** | 1.4.2 | Model serialization |

---

## 🖼️ Screenshots

### Home Page
- Feature metrics dashboard
- Overview of prediction modes
- Expandable feature categories with arrow icons
- Navigation to single/batch prediction modes

### Single Prediction Interface
- Organized input fields by category
- Expandable sections for Mean, Error, and Worst features
- Large prediction button with visual feedback
- Probability scale visualization
- Feature charts by category

### Batch Prediction Interface
- CSV file uploader
- Data preview table
- Process button with spinner
- Results dashboard with statistics
- Distribution and confidence charts
- Download button for results

### Results Display
- Color-coded predictions (Benign: Green, Malignant: Red)
- Confidence percentage prominently displayed
- Interactive Plotly charts
- Feature value visualizations
- Statistics summary

---

## ⚠️ Disclaimer

**This application is for educational and research purposes only.**

### Important Notes:
- ❌ **DO NOT** use this for clinical diagnosis
- ⚠️ **ALWAYS** consult qualified medical professionals for diagnosis
- 📋 **Machine learning models** have limitations and can make errors
- 🏥 **Professional medical evaluation** is absolutely necessary for diagnosis and treatment

This system is designed as a learning tool and demonstration of machine learning applications in healthcare. It should never be used as a substitute for professional medical advice, diagnosis, or treatment.

---

## 📝 Data Privacy

- No data is stored on servers
- All predictions are processed locally
- No user information is collected
- CSV uploads are processed in-memory and not persisted
- Results can be downloaded but are not automatically saved

---

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"
**Solution:** Ensure all requirements are installed
```bash
pip install -r requirements.txt
```

### Issue: "Port 8501 already in use"
**Solution:** Use a different port
```bash
streamlit run app.py --server.port 8502
```

### Issue: Slow predictions
**Solution:** 
- TensorFlow loads large models on first use (normal)
- Subsequent predictions are faster
- Consider using GPU-enabled TensorFlow for batch processing

### Issue: CSV upload fails
**Solution:**
- Verify all 30 required columns are present
- Check column names match exactly (case-sensitive)
- Ensure numeric values only (no text in feature columns)
- Convert any empty cells to 0

---

## 📈 Performance Optimization

For batch predictions with large datasets:
1. Use CSV format (more efficient than manual input)
2. Ensure proper feature scaling (handled automatically)
3. Process batches of up to 1000+ samples efficiently
4. Download results for external analysis and storage

---

## 🚀 Future Enhancements

Potential improvements for future versions:
- [ ] Model interpretability with SHAP values
- [ ] Feature importance visualization
- [ ] Confidence interval estimation
- [ ] Multiple model comparison
- [ ] Real-time model retraining
- [ ] Database integration for result storage
- [ ] Advanced filtering and sorting in results
- [ ] PDF report generation

---

## 📚 References

### Dataset
- **Source:** UCI Machine Learning Repository
- **Dataset:** Breast Cancer Wisconsin (Diagnostic)
- **Original Citation:** Wolberg, W.H., Street, W.N., & Mangasarian, O.L. (1995)

### Key Papers
- Deep learning applications in cancer diagnosis
- Artificial neural networks in medical imaging
- Feature extraction from cytology images

---

## 👨‍💻 Development

### Running in Development Mode
```bash
streamlit run app.py --logger.level=debug
```

### Modifying Features
To add new features or modify predictions, edit `app.py` and reload the browser (Streamlit auto-reloads on save).

### Updating Requirements
After installing new packages:
```bash
pip freeze > requirements.txt
```

---

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review error messages in the terminal
3. Verify all files are present (app.py, best_mlp.keras, scaler.joblib)
4. Ensure Python version is 3.8 or higher

---

## 📄 License

This project is provided for educational purposes. Use at your own risk and always consult medical professionals for actual diagnosis and treatment.

---

## 🙏 Acknowledgments

- TensorFlow/Keras for deep learning framework
- Streamlit for rapid UI development
- UCI Machine Learning Repository for dataset
- Plotly for interactive visualizations
- The open-source community

---

**Last Updated:** February 2026  
**Version:** 1.0.0  
**Status:** Production Ready ✅

---

*Built with ❤️ for educational purposes in cancer research and machine learning education.*
