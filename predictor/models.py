from django.db import models
from django.contrib.auth.models import User


class Student(models.Model):
    student_id  = models.CharField(max_length=20, unique=True)
    age         = models.IntegerField()
    gender      = models.CharField(max_length=10)
    department  = models.CharField(max_length=50)
    year        = models.IntegerField(default=1)
    cgpa        = models.FloatField()
    attendance  = models.FloatField()
    hostel      = models.CharField(max_length=5, default='No')
    scholarship = models.CharField(max_length=5, default='No')

    def __str__(self):
        return self.student_id


class Prediction(models.Model):
    # Text field kept for quick lookup; FK links to Student if available
    student_id          = models.CharField(max_length=20, db_index=True)
    student_obj         = models.ForeignKey(
        Student, null=True, blank=True,
        on_delete=models.SET_NULL,
        related_name='predictions',
    )
    dropout_probability = models.FloatField()
    risk_level          = models.CharField(max_length=20)
    factors             = models.TextField(default='[]')
    is_from_dataset     = models.BooleanField(default=False)
    created_at          = models.DateTimeField(auto_now_add=True)
    created_by          = models.ForeignKey(
        User, null=True, blank=True,
        on_delete=models.SET_NULL,
        related_name='predictions',
    )

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.student_id} - {self.risk_level} ({self.dropout_probability:.1f}%)"


class ModelMetrics(models.Model):
    model_name = models.CharField(max_length=50)
    accuracy   = models.FloatField()
    precision  = models.FloatField()
    recall     = models.FloatField()
    f1_score   = models.FloatField()
    roc_auc    = models.FloatField(null=True, blank=True)
    trained_at = models.DateTimeField(auto_now_add=True)
    is_best    = models.BooleanField(default=False)

    class Meta:
        verbose_name_plural = "Model Metrics"

    def __str__(self):
        return f"{self.model_name} (F1: {self.f1_score:.1f}%)"
