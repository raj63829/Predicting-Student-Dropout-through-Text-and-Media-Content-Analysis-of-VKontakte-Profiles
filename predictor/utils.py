"""
predictor/utils.py
Shared helper functions for the DropoutIQ system.
"""
import re
import pandas as pd


# -- Risk classification ------------------------------------------------------

def classify_risk(probability: float) -> str:
    """
    Classify dropout probability into risk bands.
    probability: float in [0, 1]
    """
    if probability > 0.7:
        return 'High Risk'
    if probability > 0.4:
        return 'Medium Risk'
    return 'Low Risk'


def risk_badge_class(risk_level: str) -> str:
    """Return the CSS badge class for a risk level string."""
    mapping = {
        'High Risk':   'badge-high',
        'Medium Risk': 'badge-medium',
        'Low Risk':    'badge-low',
    }
    return mapping.get(risk_level, 'badge-low')


# -- NLP: keyword-based sentiment scoring from social posts -------------------

# Keyword lexicons
_STRESS_WORDS    = {'stressed', 'stress', 'tired', 'exhausted', 'anxious',
                    'anxiety', 'worried', 'worried', 'scared', 'nervous',
                    'overwhelmed', 'burnout', 'depressed', 'sad', 'unhappy',
                    'miserable', 'hopeless', 'failing', 'fail', 'failed'}

_JOY_WORDS       = {'excited', 'happy', 'joy', 'great', 'awesome', 'won',
                    'winning', 'success', 'proud', 'celebrate', 'amazing',
                    'fantastic', 'love', 'enjoy', 'fun', 'motivated',
                    'thrilled', 'delighted', 'excellent'}

_ACADEMIC_WORDS  = {'study', 'studying', 'hackathon', 'project', 'webinar',
                    'lecture', 'placement', 'competition', 'coding', 'exam',
                    'assignment', 'research', 'lab', 'learning', 'workshop'}

_SOCIAL_WORDS    = {'friends', 'party', 'hanging', 'movies', 'weekend',
                    'netflix', 'gaming', 'social', 'outing'}


def _tokenize(text: str):
    return re.findall(r'[a-z]+', str(text).lower())


def _score_post(text: str) -> dict:
    tokens = set(_tokenize(text))
    return {
        'stress': len(tokens & _STRESS_WORDS),
        'joy':    len(tokens & _JOY_WORDS),
        'academic': len(tokens & _ACADEMIC_WORDS),
        'social': len(tokens & _SOCIAL_WORDS),
    }


def sentiment_from_posts(df_posts: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-student NLP sentiment signals from social_posts.csv.

    Expected columns: post_id, student_id, post_text, likes, comments, post_date

    Returns a DataFrame indexed on student_id with columns:
        post_stress_score, post_joy_score, post_academic_score,
        post_social_score, post_engagement_score, post_count
    """
    if df_posts.empty:
        return pd.DataFrame()

    records = []
    for _, row in df_posts.iterrows():
        scores = _score_post(row.get('post_text', ''))
        scores['student_id'] = row['student_id']
        # Engagement = (likes + comments) normalised 0-1 capped at 500
        engagement = min((row.get('likes', 0) + row.get('comments', 0)) / 500, 1.0)
        scores['engagement'] = engagement
        records.append(scores)

    df = pd.DataFrame(records)
    agg = df.groupby('student_id').agg(
        post_count=('stress', 'count'),
        post_stress_score=('stress', 'mean'),
        post_joy_score=('joy', 'mean'),
        post_academic_score=('academic', 'mean'),
        post_social_score=('social', 'mean'),
        post_engagement_score=('engagement', 'mean'),
    ).reset_index()

    # Normalise 0-1
    for col in ['post_stress_score', 'post_joy_score',
                'post_academic_score', 'post_social_score']:
        mx = agg[col].max()
        if mx > 0:
            agg[col] = agg[col] / mx

    return agg


# -- Student DB helpers -------------------------------------------------------

def get_or_create_student(student_id: str, data: dict = None):
    """
    Retrieve or create a Student record. Returns (student, created) tuple.
    data dict keys match Student model fields.
    """
    from .models import Student
    defaults = {
        'age':        int(data.get('age', 20))         if data else 20,
        'gender':     data.get('gender', 'Unknown')    if data else 'Unknown',
        'department': data.get('department', 'CSE')    if data else 'CSE',
        'year':       int(data.get('year', 1))         if data else 1,
        'cgpa':       float(data.get('cgpa', 6.0))     if data else 6.0,
        'attendance': float(data.get('attendance', 75)) if data else 75.0,
        'hostel':     data.get('hostel', 'No')         if data else 'No',
        'scholarship':data.get('scholarship', 'No')    if data else 'No',
    }
    return Student.objects.get_or_create(student_id=student_id, defaults=defaults)


def save_prediction(student_id: str, probability: float,
                    risk_level: str, factors: list, data: dict = None,
                    created_by=None):
    """
    Persist a Prediction record linked to a Student (if found).
    """
    import json
    from .models import Prediction, Student

    student_obj = None
    try:
        student_obj = Student.objects.get(student_id=student_id)
    except Student.DoesNotExist:
        if data:
            student_obj, _ = get_or_create_student(student_id, data)

    Prediction.objects.create(
        student_id=student_id,
        student_obj=student_obj,
        dropout_probability=round(probability * 100, 2),
        risk_level=risk_level,
        factors=json.dumps(factors),
        created_by=created_by if getattr(created_by, 'is_authenticated', False) else None,
    )
