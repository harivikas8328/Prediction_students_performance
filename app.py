import os
import pickle
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)


model = pickle.load(open("random_forest_model.sav", "rb"))


cat_features = [
    'gender',
    'race/ethnicity',
    'parental level of education',
    'lunch',
    'test preparation course'
]


def features(gender, race, education, lunch, course):

    # Normalize values to match training labels
    gender = gender.strip().lower()
    race = race.strip()
    education = education.strip().lower()
    lunch = lunch.strip().lower()
    course = course.strip().lower()

    input_df = pd.DataFrame([{
        'gender': gender,
        'race/ethnicity': race,
        'parental level of education': education,
        'lunch': lunch,
        'test preparation course': course
    }])

    # One-hot encode WITHOUT drop_first
    input_encoded = pd.get_dummies(input_df)

    # Align with model training columns
    input_aligned = input_encoded.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    return model.predict(input_aligned)


@app.route('/')
def show_form():
    return render_template('predict.html')   

@app.route('/result', methods=["POST"])
def results():
    if request.method == 'POST':
        gender = request.form['gender']
        race = request.form['race']
        education = request.form['education']
        lunch = request.form['lunch']
        course = request.form['course']

       
        pred_values = features(gender, race, education, lunch, course)
        pred_values = pred_values[0]  

        math_score = round(pred_values[0], 0)
        reading_score = round(pred_values[1], 0)
        writing_score = round(pred_values[2], 0)

        return render_template(
            'result.html',
            gender=gender, race=race, education=education,
            lunch=lunch, course=course,
            math_score=math_score,
            reading_score=reading_score,
            writing_score=writing_score
        )


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run()
