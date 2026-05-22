import json
import os
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.conf import settings

from .ml_pipeline import (train_all_models, get_dataset_stats,
                           predict_student, get_graph_stats, MODELS_DIR)
from .forms import LoginForm, RegisterForm, DatasetUploadForm


# -- Helpers -------------------------------------------------------------------

def _model_results():
    path = os.path.join(MODELS_DIR, 'results.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _model_trained():
    return os.path.exists(os.path.join(MODELS_DIR, 'best_model.pkl'))


# -- Authentication ------------------------------------------------------------

def login_view(request):
    if request.user.is_authenticated:
        return redirect('home')
    form = LoginForm(request, data=request.POST or None)
    if request.method == 'POST':
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            next_url = request.GET.get('next', 'home')
            return redirect(next_url)
        messages.error(request, 'Invalid username or password.')
    return render(request, 'predictor/login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')


def register_view(request):
    if request.user.is_authenticated:
        return redirect('home')
    form = RegisterForm(request.POST or None)
    if request.method == 'POST':
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, f'Welcome, {user.username}!')
            return redirect('home')
        messages.error(request, 'Please correct the errors below.')
    return render(request, 'predictor/register.html', {'form': form})


# -- Main pages ----------------------------------------------------------------

@login_required
def home(request):
    trained     = _model_trained()
    best_metrics = None
    if trained:
        data = _model_results()
        best = data.get('best_model')
        if best and best in data:
            best_metrics = {**data[best], 'name': best}
    return render(request, 'predictor/home.html', {
        'model_trained': trained,
        'best_metrics':  best_metrics,
    })


@login_required
def train_models(request):
    return render(request, 'predictor/train.html', {
        'model_list': ['Random Forest', 'Gradient Boosting',
                       'Logistic Regression', 'AdaBoost', 'CatBoost'],
    })


@login_required
def upload_dataset(request):
    expected_files = [
        'students.csv', 'social_posts.csv', 'emotions.csv',
        'music_preferences.csv', 'image_features.csv', 'video_features.csv',
        'friends_graph.csv', 'activity_logs.csv', 'dropout_labels.csv',
    ]
    dataset_dir = settings.DATASET_DIR
    os.makedirs(dataset_dir, exist_ok=True)

    form = DatasetUploadForm(request.POST or None, request.FILES or None)
    if request.method == 'POST' and form.is_valid():
        uploaded = request.FILES['csv_file']
        filename = os.path.basename(uploaded.name)
        if filename not in expected_files:
            messages.error(request, f'{filename} is not one of the expected dataset files.')
        else:
            destination = os.path.join(dataset_dir, filename)
            with open(destination, 'wb+') as out:
                for chunk in uploaded.chunks():
                    out.write(chunk)
            messages.success(request, f'{filename} uploaded successfully.')
            return redirect('upload_dataset')

    present = sorted(name for name in expected_files
                     if os.path.exists(os.path.join(dataset_dir, name)))
    missing = [name for name in expected_files if name not in present]

    return render(request, 'predictor/upload.html', {
        'form': form,
        'expected_files': expected_files,
        'present_files': present,
        'missing_files': missing,
        'dataset_dir': dataset_dir,
    })


@csrf_exempt
@login_required
def api_train(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    try:
        results, best_name, df = train_all_models()
        from .models import ModelMetrics
        ModelMetrics.objects.all().delete()
        for name, m in results.items():
            ModelMetrics.objects.create(
                model_name=name,
                accuracy=m['accuracy'], precision=m['precision'],
                recall=m['recall'], f1_score=m['f1'],
                roc_auc=m.get('roc_auc'),
                is_best=(name == best_name),
            )
        serializable = {name: dict(m) for name, m in results.items()}
        return JsonResponse({'success': True, 'best_model': best_name,
                             'results': serializable})
    except Exception as e:
        import traceback
        return JsonResponse({'error': str(e),
                             'trace': traceback.format_exc()}, status=500)


@login_required
def dashboard(request):
    trained       = _model_trained()
    stats         = get_dataset_stats() if trained else {}
    model_results = _model_results()
    return render(request, 'predictor/dashboard.html', {
        'model_trained':      trained,
        'stats':              stats,
        'model_results':      model_results,
        'stats_json':         json.dumps(stats, default=str),
        'model_results_json': json.dumps(model_results),
    })


@login_required
def student_list(request):
    trained     = _model_trained()
    stats       = get_dataset_stats() if trained else {}
    risk_filter = request.GET.get('risk', 'all')
    dept_filter = request.GET.get('dept', 'all')
    search      = request.GET.get('q', '').strip().lower()
    students    = stats.get('risk_data', [])

    if risk_filter != 'all':
        students = [s for s in students if s['risk_level'] == risk_filter]
    if dept_filter != 'all':
        students = [s for s in students if s['department'] == dept_filter]
    if search:
        students = [s for s in students
                    if search in s['student_id'].lower() or
                       search in s['department'].lower()]

    departments = sorted({s['department'] for s in stats.get('risk_data', [])})
    return render(request, 'predictor/student_list.html', {
        'students':      students[:300],
        'total':         len(students),
        'model_trained': trained,
        'risk_filter':   risk_filter,
        'dept_filter':   dept_filter,
        'search':        search,
        'departments':   departments,
    })


@login_required
def predict(request):
    from .forms import StudentPredictionForm
    form = StudentPredictionForm()
    return render(request, 'predictor/predict.html', {'form': form})


@csrf_exempt
@login_required
def api_predict(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    try:
        data   = json.loads(request.body)
        result = predict_student(data)

        # Save to database
        try:
            from .utils import save_prediction
            student_id = data.get('student_id', '').strip() or 'UNKNOWN'
            save_prediction(
                student_id  = student_id,
                probability = result['probability'] / 100,
                risk_level  = result['risk_level'],
                factors     = result['factors'],
                data        = data,
                created_by  = request.user,
            )
        except Exception:
            pass  # Do not fail prediction if DB save fails

        return JsonResponse(result)
    except Exception as e:
        import traceback
        return JsonResponse({'error': str(e),
                             'trace': traceback.format_exc()}, status=500)


@login_required
def model_comparison(request):
    model_results = _model_results()
    return render(request, 'predictor/compare.html', {
        'model_results':      model_results,
        'model_results_json': json.dumps(model_results),
    })


@login_required
def graph_analysis(request):
    trained      = _model_trained()
    graph_stats  = get_graph_stats(limit=100)
    stats        = get_dataset_stats() if trained else {}
    risk_map     = {s['student_id']: s['risk_level']
                    for s in stats.get('risk_data', [])}
    return render(request, 'predictor/graph.html', {
        'graph_stats':      graph_stats,
        'graph_stats_json': json.dumps(graph_stats),
        'risk_map_json':    json.dumps(risk_map),
        'model_trained':    trained,
    })


@login_required
def reports(request):
    trained       = _model_trained()
    stats         = get_dataset_stats() if trained else {}
    model_results = _model_results()

    # Recent predictions from DB
    from .models import Prediction
    recent_predictions = Prediction.objects.all()[:50]

    return render(request, 'predictor/reports.html', {
        'model_trained':   trained,
        'stats':           stats,
        'model_results':   model_results,
        'recent_preds':    recent_predictions,
        'stats_json':      json.dumps(stats, default=str),
    })
