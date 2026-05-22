import csv
import os
import random
from datetime import date, timedelta

from django.conf import settings
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = 'Generate a deterministic sample dataset for DropoutIQ.'

    def add_arguments(self, parser):
        parser.add_argument('--rows', type=int, default=160)

    def handle(self, *args, **options):
        random.seed(42)
        rows = max(options['rows'], 60)
        dataset_dir = settings.DATASET_DIR
        os.makedirs(dataset_dir, exist_ok=True)

        departments = ['CSE', 'ECE', 'EEE', 'MECH', 'CIVIL', 'IT', 'MBA', 'AI&DS']
        posts_bank = [
            'Studying for exam and finishing project work',
            'Feeling stressed and anxious about assignments',
            'Happy after coding competition success',
            'Weekend party with friends and movies',
            'Tired but attending webinar and lab session',
            'Motivated for placement preparation and research',
        ]

        students = []
        for i in range(1, rows + 1):
            sid = f'S{1000 + i}'
            risk_seed = random.random()
            cgpa = round(random.uniform(4.0, 6.2) if risk_seed > 0.78 else random.uniform(6.0, 9.4), 2)
            attendance = round(random.uniform(45, 68) if risk_seed > 0.78 else random.uniform(70, 96), 1)
            anxiety = round(random.uniform(0.45, 0.9) if risk_seed > 0.78 else random.uniform(0.05, 0.45), 2)
            sadness = round(random.uniform(0.35, 0.8) if risk_seed > 0.78 else random.uniform(0.05, 0.35), 2)
            joy = round(max(0.05, 0.85 - sadness - random.uniform(0, 0.25)), 2)
            anger = round(random.uniform(0.05, 0.35), 2)
            neutral = round(max(0.05, 1 - joy - sadness - anger - anxiety), 2)
            entertainment = round(random.uniform(0.55, 0.95) if risk_seed > 0.78 else random.uniform(0.15, 0.6), 2)
            webinar = round(random.uniform(0.05, 0.45) if risk_seed > 0.78 else random.uniform(0.45, 0.95), 2)
            party = round(random.uniform(0.4, 0.9) if risk_seed > 0.78 else random.uniform(0.05, 0.45), 2)
            dropout = 1 if (cgpa < 5.8 and attendance < 70 and anxiety > 0.45) else 0

            students.append({
                'student_id': sid,
                'age': random.randint(18, 24),
                'gender': random.choice(['Male', 'Female']),
                'department': random.choice(departments),
                'year': random.randint(1, 4),
                'cgpa': cgpa,
                'attendance': attendance,
                'hostel': random.choice(['Yes', 'No']),
                'scholarship': random.choice(['Yes', 'No']),
                'joy': joy,
                'sadness': sadness,
                'anger': anger,
                'anxiety': anxiety,
                'neutral': neutral,
                'webinar_activity': webinar,
                'entertainment_activity': entertainment,
                'social_activity': round(random.uniform(0.1, 0.9), 2),
                'party_scene': party,
                'dropout': dropout,
            })

        def write_csv(name, fieldnames, row_builder):
            path = os.path.join(dataset_dir, name)
            with open(path, 'w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                for item in students:
                    writer.writerow(row_builder(item))

        write_csv('students.csv',
                  ['student_id', 'age', 'gender', 'department', 'year', 'cgpa',
                   'attendance', 'hostel', 'scholarship'],
                  lambda s: {k: s[k] for k in ['student_id', 'age', 'gender',
                                                'department', 'year', 'cgpa',
                                                'attendance', 'hostel',
                                                'scholarship']})
        write_csv('emotions.csv',
                  ['student_id', 'joy', 'sadness', 'anger', 'anxiety', 'neutral'],
                  lambda s: {k: s[k] for k in ['student_id', 'joy', 'sadness',
                                                'anger', 'anxiety', 'neutral']})
        write_csv('music_preferences.csv',
                  ['student_id', 'pop', 'rock', 'rap', 'classical', 'electronic'],
                  lambda s: {'student_id': s['student_id'],
                             'pop': round(random.random(), 2),
                             'rock': round(random.random(), 2),
                             'rap': round(random.random(), 2),
                             'classical': round(random.random(), 2),
                             'electronic': round(random.random(), 2)})
        write_csv('image_features.csv',
                  ['student_id', 'educational_space', 'party_scene',
                   'travel_scene', 'sports_scene', 'lab_scene'],
                  lambda s: {'student_id': s['student_id'],
                             'educational_space': round(1 - s['party_scene'], 2),
                             'party_scene': s['party_scene'],
                             'travel_scene': round(random.uniform(0.05, 0.8), 2),
                             'sports_scene': round(random.uniform(0.05, 0.8), 2),
                             'lab_scene': round(random.uniform(0.1, 0.9), 2)})
        write_csv('video_features.csv',
                  ['student_id', 'webinar_activity', 'entertainment_activity',
                   'social_activity'],
                  lambda s: {k: s[k] for k in ['student_id', 'webinar_activity',
                                                'entertainment_activity',
                                                'social_activity']})
        write_csv('activity_logs.csv',
                  ['student_id', 'daily_posts', 'avg_screen_time',
                   'login_frequency'],
                  lambda s: {'student_id': s['student_id'],
                             'daily_posts': random.randint(0, 30),
                             'avg_screen_time': round(random.uniform(3, 13), 1),
                             'login_frequency': random.randint(2, 30)})
        write_csv('dropout_labels.csv',
                  ['student_id', 'dropout'],
                  lambda s: {'student_id': s['student_id'], 'dropout': s['dropout']})

        with open(os.path.join(dataset_dir, 'social_posts.csv'), 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['post_id', 'student_id', 'post_text', 'likes', 'comments', 'post_date'])
            writer.writeheader()
            post_id = 1
            start = date.today() - timedelta(days=90)
            for s in students:
                for _ in range(2):
                    writer.writerow({
                        'post_id': post_id,
                        'student_id': s['student_id'],
                        'post_text': random.choice(posts_bank),
                        'likes': random.randint(0, 120),
                        'comments': random.randint(0, 30),
                        'post_date': start + timedelta(days=random.randint(0, 90)),
                    })
                    post_id += 1

        with open(os.path.join(dataset_dir, 'friends_graph.csv'), 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['student_id', 'friend_id'])
            writer.writeheader()
            ids = [s['student_id'] for s in students]
            for sid in ids:
                for friend in random.sample(ids, k=3):
                    if friend != sid:
                        writer.writerow({'student_id': sid, 'friend_id': friend})

        self.stdout.write(self.style.SUCCESS(
            f'Generated {rows} sample students in {dataset_dir}'
        ))
