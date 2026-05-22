from django.contrib import admin
from .models import Student, Prediction, ModelMetrics


@admin.register(Student)
class StudentAdmin(admin.ModelAdmin):
    list_display  = ('student_id', 'age', 'gender', 'department', 'year', 'cgpa', 'attendance')
    list_filter   = ('department', 'gender', 'hostel', 'scholarship')
    search_fields = ('student_id', 'department')
    ordering      = ('student_id',)


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display  = ('student_id', 'risk_level', 'dropout_probability', 'is_from_dataset', 'created_at')
    list_filter   = ('risk_level', 'is_from_dataset')
    search_fields = ('student_id',)
    ordering      = ('-created_at',)
    readonly_fields = ('created_at',)


@admin.register(ModelMetrics)
class ModelMetricsAdmin(admin.ModelAdmin):
    list_display = ('model_name', 'accuracy', 'f1_score', 'roc_auc', 'is_best', 'trained_at')
    list_filter  = ('is_best',)
    ordering     = ('-trained_at',)
