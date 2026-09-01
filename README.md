# HealthAssist AI: Medical Context Conversational Agent and Exploratory Data System

An end-to-end healthcare assistant application featuring a custom-trained deep learning intent classification chatbot and a clinical data analysis subsystem. The platform processes natural language inquiries to classify health-related intents, maps symptoms to corresponding contexts, and evaluates structured medical datasets for clinical predictive baselines.

## Key Architectural Features
- Custom Neural Network Chatbot: Implements a sequential Deep Neural Network architecture trained on tokenized token vocabularies to perform multi-class intent classification for health dialogue management.
- Natural Language Preprocessing Pipeline: Employs string tokenization, lemmatization, and serialization processing layers to compile distinct word vectors and structural target intents.
- Clinical Exploratory Data Analysis: Features dedicated statistical pipelines to ingest and evaluate tabular cardiovascular health parameters to draw correlative insights from physiological datasets.
- Desktop Interface Deployment: Configures an independent graphical user interface layer enabling real-time string inputs and rapid automated model classification feedback.

## Tech Stack and Dependencies
- Core Language: Python 3.x
- Deep Learning Framework: TensorFlow / Keras (H5 Model Optimization)
- Scientific Computing and Data Engineering: NumPy, Pandas, Scikit-learn
- Token Serialization: Pickle Framework (PKL Object Tracking)
- Graphical User Interface: Tkinter / Native GUI Engines
- Interactive Notebooks: Jupyter Environment (Exploratory Data Analysis)

## Repository Directory Structure and Component Mapping
- training_py.py: Core preprocessing pipeline handling raw text parsing, token vectorization, target class encoding, and deep neural network compilation.
- chatbotmodel.h5 / chatbot_model.model: Serialized, fully trained deep neural network weights optimized for real-time inference routing.
- intents.json: Structured knowledge base defining language intent entities, contextual token tags, and deterministic programmatic response matrices.
- words.pkl / classes.pkl: Serialized token vocabularies and class tracking matrices utilized to decode interface string inputs during inference runtime.
- chatbot_py.py / gui.py: Application deployment engines handling real-time string capturing, input vector transformation, and interface rendering.
- Data_Analysis.ipynb / heart-disease.csv: Exploratory statistical scripts analyzing biological baseline factors for automated health assessments.

## Installation and Local Setup

1. Clone the Repository:
   ```bash
   git clone https://github.com
   cd HealthAssist-AI
   ```

2. Environment Configuration:
   Isolate dependencies using a localized Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. Local Execution:
   Install core scientific and deep learning dependencies, then initialize the model optimization script or deployment layer:
   ```bash
   pip install tensorflow numpy pandas scikit-learn
   python training_py.py  # To recompile and evaluate the neural network pipeline
   python gui.py         # To launch the conversational agent desktop application
   ```
