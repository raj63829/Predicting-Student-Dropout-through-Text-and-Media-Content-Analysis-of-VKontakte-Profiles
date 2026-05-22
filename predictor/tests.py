import json
import os
import tempfile
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from .models import Prediction


class AuthFlowTests(TestCase):
    def test_home_requires_login(self):
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 302)
        self.assertIn('/login/', response['Location'])

    def test_register_creates_authenticated_user(self):
        response = self.client.post(reverse('register'), {
            'username': 'mentor1',
            'email': 'mentor@example.com',
            'password1': 'StrongPass123!',
            'password2': 'StrongPass123!',
        })
        self.assertEqual(response.status_code, 302)
        self.assertTrue(User.objects.filter(username='mentor1').exists())


class DatasetUploadTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='admin1', password='pass12345')
        self.client.force_login(self.user)

    def test_upload_accepts_expected_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            with override_settings(DATASET_DIR=tmp):
                upload = SimpleUploadedFile(
                    'students.csv',
                    b'student_id,age,gender,department,year,cgpa,attendance,hostel,scholarship\nS1,20,Male,CSE,2,8.1,91,No,Yes\n',
                    content_type='text/csv',
                )
                response = self.client.post(reverse('upload_dataset'), {'csv_file': upload})
                self.assertEqual(response.status_code, 302)
                self.assertTrue(os.path.exists(os.path.join(tmp, 'students.csv')))


class PredictionPersistenceTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='mentor2', password='pass12345')
        self.client.force_login(self.user)

    @patch('predictor.views.predict_student')
    def test_api_predict_saves_prediction(self, mock_predict):
        mock_predict.return_value = {
            'probability': 82.0,
            'risk_level': 'High Risk',
            'factors': ['Low attendance'],
        }
        response = self.client.post(
            reverse('api_predict'),
            data=json.dumps({
                'student_id': 'S9001',
                'department': 'CSE',
                'cgpa': 5.0,
                'attendance': 55,
                'gender': 'Male',
            }),
            content_type='application/json',
        )
        self.assertEqual(response.status_code, 200)
        saved = Prediction.objects.get(student_id='S9001')
        self.assertEqual(saved.risk_level, 'High Risk')
        self.assertEqual(saved.created_by, self.user)
