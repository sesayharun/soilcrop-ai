# SoilCrop AI

SoilCrop AI is a Flask and machine-learning web application that recommends suitable crops from soil nutrients and environmental measurements. It includes user accounts, ranked predictions, personal history, model analytics and downloadable PDF reports.

## Features

- Secure registration, login and logout
- Random Forest crop recommendation across 22 crop classes
- Top-three predictions with confidence scores
- User-specific prediction history
- Model metrics and feature-importance dashboard
- PDF recommendation report
- Responsive interface, input validation and CSRF protection

## Dataset

The project uses `Crop_recommendation.csv`, containing 2,200 balanced records and these columns: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`, and `label`.

The public dataset was derived primarily from Indian agricultural and climate data. The application is therefore an academic decision-support prototype and should not replace local field testing or agronomic advice in Sierra Leone.

## Local setup on Windows

```bash
git clone YOUR_REPOSITORY_URL
cd soilcrop-ai
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

Place the dataset at `data/Crop_recommendation.csv`, copy `.env.example` to `.env`, and change `SECRET_KEY`.

Train the model and start the server:

```bash
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000`.

## Project structure

```text
soilcrop-ai/
├── app.py                 # Flask routes, database and forms
├── config.py              # Environment-based configuration
├── train_model.py         # Training and evaluation pipeline
├── crop_profiles.py       # Crop descriptions and guidance
├── data/                  # Local dataset (ignored by Git)
├── artifacts/             # Generated model outputs (ignored by Git)
├── static/                # CSS and JavaScript
├── templates/             # Jinja pages
├── tests/                 # Automated application tests
└── requirements.txt
```

## Responsible use
## Project Documentation

The complete project document provides additional information about the system background, dataset, methodology, implementation, model evaluation and results.

[Read the SoilCrop AI Project Documentation](docs/SoilCrop_AI_Project_Documentation.pdf)


Model confidence reflects patterns in the training dataset, not a guarantee of crop performance. Validate recommendations using local soil tests, location-specific climate information and qualified agricultural guidance.

## Author

Harun A Sesay — Computer Science, University of Makeni.

