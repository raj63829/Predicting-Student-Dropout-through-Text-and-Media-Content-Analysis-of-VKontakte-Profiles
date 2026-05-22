from django.urls import path
from . import views

urlpatterns = [
    # -- Auth -----------------------------------------------------------------
    path('login/',    views.login_view,    name='login'),
    path('logout/',   views.logout_view,   name='logout'),
    path('register/', views.register_view, name='register'),

    # -- Main pages ------------------------------------------------------------
    path('',           views.home,             name='home'),
    path('train/',     views.train_models,      name='train_models'),
    path('upload/',    views.upload_dataset,    name='upload_dataset'),
    path('dashboard/', views.dashboard,         name='dashboard'),
    path('students/',  views.student_list,      name='student_list'),
    path('predict/',   views.predict,           name='predict'),
    path('compare/',   views.model_comparison,  name='model_comparison'),
    path('graph/',     views.graph_analysis,    name='graph_analysis'),
    path('reports/',   views.reports,           name='reports'),

    # -- API endpoints ---------------------------------------------------------
    path('api/train/',   views.api_train,   name='api_train'),
    path('api/predict/', views.api_predict, name='api_predict'),
]
