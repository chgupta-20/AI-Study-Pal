from flask import Flask, render_template, request
from helper import (
    study_df,
    predict_difficulty,
    generate_plan,
    make_tip,
    extractive_summary,
    get_study_paragraph,
    get_random_quiz,
)

app = Flask(__name__)
SUBJECTS = sorted(study_df["subject"].unique().tolist())

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        subject = request.form["subject"]
        hours = request.form["hours"]
        sample_question = request.form.get("sample_question", "").strip()

        plan = generate_plan(subject, hours)
        paragraph = get_study_paragraph(subject)
        tip = make_tip(paragraph) if paragraph else "No study material found for this subject."
        summary = extractive_summary(paragraph) if paragraph else "No summary available."

        quiz = get_random_quiz(subject)
        quiz_pred = predict_difficulty(quiz["question"]) if quiz["difficulty"] != "N/A" else "N/A"
        custom_pred = predict_difficulty(sample_question) if sample_question else None

        return render_template(
            "index.html",
            subjects=SUBJECTS,
            selected_subject=subject,
            hours=hours,
            sample_question=sample_question,
            plan=plan,
            tip=tip,
            summary=summary,
            quiz=quiz,
            quiz_pred=quiz_pred,
            custom_pred=custom_pred,
        )

    return render_template("index.html", subjects=SUBJECTS)

if __name__ == "__main__":
    app.run(debug=True)
