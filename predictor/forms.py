"""
predictor/forms.py
Django Forms for the DropoutIQ system.
"""
from django import forms
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.models import User


# -- Auth forms ---------------------------------------------------------------

class LoginForm(AuthenticationForm):
    username = forms.CharField(
        widget=forms.TextInput(attrs={
            'placeholder': 'Username',
            'autocomplete': 'username',
            'id': 'id_username',
        }),
        label='Username',
    )
    password = forms.CharField(
        widget=forms.PasswordInput(attrs={
            'placeholder': 'Password',
            'autocomplete': 'current-password',
            'id': 'id_password',
        }),
        label='Password',
    )


class RegisterForm(UserCreationForm):
    email = forms.EmailField(
        required=True,
        widget=forms.EmailInput(attrs={
            'placeholder': 'Email address',
            'id': 'id_email',
        }),
    )
    username = forms.CharField(
        widget=forms.TextInput(attrs={
            'placeholder': 'Choose a username',
            'id': 'id_reg_username',
        }),
    )
    password1 = forms.CharField(
        widget=forms.PasswordInput(attrs={
            'placeholder': 'Password',
            'id': 'id_reg_password1',
        }),
        label='Password',
    )
    password2 = forms.CharField(
        widget=forms.PasswordInput(attrs={
            'placeholder': 'Confirm password',
            'id': 'id_reg_password2',
        }),
        label='Confirm Password',
    )

    class Meta:
        model = User
        fields = ('username', 'email', 'password1', 'password2')


# -- Prediction form ----------------------------------------------------------

DEPT_CHOICES = [
    ('CSE', 'CSE'),
    ('ECE', 'ECE'),
    ('EEE', 'EEE'),
    ('MECH', 'MECH'),
    ('CIVIL', 'CIVIL'),
    ('IT', 'IT'),
    ('MBA', 'MBA'),
    ('AI&DS', 'AI&DS'),
]

GENDER_CHOICES = [('Male', 'Male'), ('Female', 'Female')]
YES_NO = [('Yes', 'Yes'), ('No', 'No')]
YEAR_CHOICES = [(str(i), f'Year {i}') for i in range(1, 5)]


class StudentPredictionForm(forms.Form):
    student_id  = forms.CharField(
        max_length=20, required=False,
        widget=forms.TextInput(attrs={'placeholder': 'e.g. S2001', 'id': 'id_pred_student_id'}),
        label='Student ID (optional)',
    )
    age = forms.IntegerField(
        min_value=17, max_value=35, initial=20,
        widget=forms.NumberInput(attrs={'id': 'id_pred_age'}),
    )
    gender = forms.ChoiceField(
        choices=GENDER_CHOICES,
        widget=forms.Select(attrs={'id': 'id_pred_gender'}),
    )
    department = forms.ChoiceField(
        choices=DEPT_CHOICES,
        widget=forms.Select(attrs={'id': 'id_pred_department'}),
    )
    year = forms.ChoiceField(
        choices=YEAR_CHOICES,
        widget=forms.Select(attrs={'id': 'id_pred_year'}),
    )
    cgpa = forms.FloatField(
        min_value=0, max_value=10, initial=6.5,
        widget=forms.NumberInput(attrs={'step': '0.01', 'id': 'id_pred_cgpa'}),
        label='CGPA',
    )
    attendance = forms.FloatField(
        min_value=0, max_value=100, initial=75,
        widget=forms.NumberInput(attrs={'step': '1', 'id': 'id_pred_attendance'}),
        label='Attendance (%)',
    )
    hostel = forms.ChoiceField(
        choices=YES_NO,
        widget=forms.Select(attrs={'id': 'id_pred_hostel'}),
        label='Hostel Resident',
    )
    scholarship = forms.ChoiceField(
        choices=YES_NO,
        widget=forms.Select(attrs={'id': 'id_pred_scholarship'}),
    )


class DatasetUploadForm(forms.Form):
    csv_file = forms.FileField(
        label='Dataset CSV file',
        help_text='Upload one of the required CSV files, such as students.csv or emotions.csv.',
        widget=forms.FileInput(attrs={'accept': '.csv'}),
    )

    def clean_csv_file(self):
        uploaded = self.cleaned_data['csv_file']
        if not uploaded.name.lower().endswith('.csv'):
            raise forms.ValidationError('Only .csv files are supported.')
        return uploaded
