"""
predictor/ml_pipeline.py
Full ML pipeline for DropoutIQ.
Sources: students, emotions, music_preferences, image_features, video_features,
         activity_logs, dropout_labels, social_posts, friends_graph
"""
import pandas as pd
import numpy as np
import joblib
import os
import json
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# -- Paths ---------------------------------------------------------------------
# datasets/ lives at the project root (same level as manage.py)
_HERE       = os.path.dirname(os.path.abspath(__file__))     # predictor/
BASE_DIR    = os.path.dirname(_HERE)                          # project root
DATASET_DIR = os.path.join(_HERE, 'dataset')
MODELS_DIR  = os.path.join(_HERE, 'ml_models')


# -- Raw data loaders ----------------------------------------------------------

def _load_raw():
    """Merge all 9 CSV sources on student_id."""
    def read(name):
        return pd.read_csv(os.path.join(DATASET_DIR, name))

    students = read('students.csv')
    emotions = read('emotions.csv')
    music    = read('music_preferences.csv')
    image    = read('image_features.csv')
    video    = read('video_features.csv')
    activity = read('activity_logs.csv')

    df = (students
          .merge(emotions, on='student_id', how='left')
          .merge(music,    on='student_id', how='left')
          .merge(image,    on='student_id', how='left')
          .merge(video,    on='student_id', how='left')
          .merge(activity, on='student_id', how='left'))

    # -- social_posts.csv: NLP keyword sentiment features ------------------
    posts_path = os.path.join(DATASET_DIR, 'social_posts.csv')
    if os.path.exists(posts_path):
        try:
            from .utils import sentiment_from_posts
            posts    = pd.read_csv(posts_path)
            nlp_feat = sentiment_from_posts(posts)
            if not nlp_feat.empty:
                df = df.merge(nlp_feat, on='student_id', how='left')
        except Exception:
            pass   # Gracefully degrade if NLP fails

    return df


def _build_target(df):
    """
    Combine the dropout_labels.csv signal (when reliable) with a
    domain-informed dropout score derived from academic/social features.

    Strategy:
      domain_score -> continuous risk proxy (always computable)
      labels_score -> 0/1 from dropout_labels.csv (may be noisy)
      final_target -> 0.6 * domain + 0.4 * labels  (blended)
    """
    scholar_risk = df['scholarship'].map({'Yes': -3, 'No': 0}).fillna(0)
    hostel_risk  = df['hostel'].map({'Yes': -1, 'No': 0}).fillna(0)

    domain_score = (
        (10 - df['cgpa'].fillna(7))          * 0.30 +
        (100 - df['attendance'].fillna(75))   * 0.25 +
        df.get('sadness',    pd.Series(0.2, index=df.index)).fillna(0.2) * 15 +
        df.get('anxiety',    pd.Series(0.2, index=df.index)).fillna(0.2) * 10 +
        df.get('entertainment_activity',
               pd.Series(0.5, index=df.index)).fillna(0.5) * 8 +
        df.get('party_scene',
               pd.Series(0.2, index=df.index)).fillna(0.2) * 6 +
        (1 - df.get('webinar_activity',
                    pd.Series(0.5, index=df.index)).fillna(0.5)) * 8 +
        df.get('avg_screen_time',
               pd.Series(5, index=df.index)).fillna(5) * 0.5 -
        df.get('joy',
               pd.Series(0.3, index=df.index)).fillna(0.3) * 5 +
        # NLP social post features (if available)
        df.get('post_stress_score',
               pd.Series(0, index=df.index)).fillna(0) * 8 -
        df.get('post_joy_score',
               pd.Series(0, index=df.index)).fillna(0) * 5 +
        scholar_risk + hostel_risk
    )

    # Normalise domain_score to [0,1]
    d_min, d_max = domain_score.min(), domain_score.max()
    if d_max > d_min:
        domain_norm = (domain_score - d_min) / (d_max - d_min)
    else:
        domain_norm = pd.Series(0.5, index=df.index)

    # Try to load dropout_labels.csv for blending
    labels_path = os.path.join(DATASET_DIR, 'dropout_labels.csv')
    blend_target = None

    if os.path.exists(labels_path):
        try:
            labels_df = pd.read_csv(labels_path)
            # Expect columns: student_id, dropout (0/1)
            label_col = [c for c in labels_df.columns
                         if c.lower() not in ('student_id',)]
            if label_col:
                label_col = label_col[0]
                labels_df = labels_df[['student_id', label_col]].rename(
                    columns={label_col: '_label'})
                merged = df[['student_id']].merge(labels_df, on='student_id',
                                                  how='left')
                label_vals = merged['_label'].fillna(domain_norm > 0.6)
                # Blended probability: 60% domain + 40% external label
                blended = 0.6 * domain_norm + 0.4 * label_vals.astype(float)
                threshold = blended.quantile(0.83)
                blend_target = (blended >= threshold).astype(int)
        except Exception:
            pass

    if blend_target is not None:
        return blend_target, domain_norm
    else:
        threshold = domain_norm.quantile(0.83)
        return (domain_norm >= threshold).astype(int), domain_norm


def _encode(df):
    df = df.copy()
    df['gender_enc']      = (df['gender']      == 'Male').astype(int)
    df['hostel_enc']      = (df['hostel']       == 'Yes').astype(int)
    df['scholarship_enc'] = (df['scholarship']  == 'Yes').astype(int)
    dept_dummies = pd.get_dummies(df['department'], prefix='dept')
    return pd.concat([df, dept_dummies], axis=1)


def _feature_list(df):
    base     = ['age', 'cgpa', 'attendance', 'year',
                'gender_enc', 'hostel_enc', 'scholarship_enc']
    emotion  = ['joy', 'sadness', 'anger', 'anxiety', 'neutral']
    music    = ['pop', 'rock', 'rap', 'classical', 'electronic']
    image_f  = ['educational_space', 'party_scene', 'travel_scene',
                'sports_scene', 'lab_scene']
    video    = ['webinar_activity', 'entertainment_activity', 'social_activity']
    activity = ['daily_posts', 'avg_screen_time', 'login_frequency']
    # NLP features from social_posts.csv (optional)
    nlp      = [c for c in ['post_stress_score', 'post_joy_score',
                             'post_academic_score', 'post_social_score',
                             'post_engagement_score', 'post_count']
                if c in df.columns]
    dept     = sorted(c for c in df.columns if c.startswith('dept_'))
    return base + emotion + music + image_f + video + activity + nlp + dept


def load_and_merge_data():
    df = _load_raw()
    df = _encode(df)
    df['dropout'], df['dropout_score'] = _build_target(df)
    return df


def get_feature_columns(df):
    return _feature_list(df)


# -- Chart helpers -------------------------------------------------------------

def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight',
                facecolor='#0f172a', edgecolor='none')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded


def _cm_image(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=['Retained', 'Dropout'],
                yticklabels=['Retained', 'Dropout'],
                ax=ax, linewidths=0.5, linecolor='#334155',
                annot_kws={'size': 14, 'color': 'white', 'weight': 'bold'})
    ax.set_title(f'{model_name}\nConfusion Matrix', color='#f8fafc',
                 fontsize=13, pad=12)
    ax.set_xlabel('Predicted', color='#94a3b8', fontsize=11)
    ax.set_ylabel('Actual',    color='#94a3b8', fontsize=11)
    ax.tick_params(colors='#94a3b8')
    plt.setp(ax.get_xticklabels(), color='#94a3b8')
    plt.setp(ax.get_yticklabels(), color='#94a3b8')
    return fig_to_base64(fig)


def _feat_importance_image(model, feature_cols, model_name):
    try:
        if hasattr(model, 'feature_importances_'):
            imp = model.feature_importances_
        elif hasattr(model, 'named_steps'):
            clf = model.named_steps.get('clf')
            if clf and hasattr(clf, 'coef_'):
                imp = np.abs(clf.coef_[0])
            else:
                return None
        else:
            return None

        idx = np.argsort(imp)[-15:]
        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')
        ax.barh([feature_cols[i] for i in idx],
                imp[idx], color='#3b82f6', edgecolor='none')
        ax.set_title(f'{model_name} - Top Feature Importances',
                     color='#f8fafc', fontsize=12)
        ax.tick_params(colors='#94a3b8', labelsize=9)
        ax.set_xlabel('Importance', color='#94a3b8')
        ax.spines[:].set_visible(False)
        ax.xaxis.grid(True, color='#1e2d4a', linewidth=0.5)
        return fig_to_base64(fig)
    except Exception:
        return None


# -- Training ------------------------------------------------------------------

def train_all_models():
    df           = load_and_merge_data()
    feature_cols = _feature_list(df)
    X            = df[feature_cols].fillna(0)
    y            = df['dropout']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models_config = {
        'Random Forest': RandomForestClassifier(
            n_estimators=150, random_state=42,
            class_weight='balanced', min_samples_leaf=2),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=150, random_state=42,
            learning_rate=0.08, subsample=0.8),
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(
                max_iter=2000, random_state=42,
                class_weight='balanced', C=0.5))
        ]),
        'AdaBoost': AdaBoostClassifier(
            n_estimators=150, random_state=42, learning_rate=0.8),
    }

    try:
        from catboost import CatBoostClassifier
        models_config['CatBoost'] = CatBoostClassifier(
            iterations=150, random_seed=42, verbose=0,
            class_weights={0: 1, 1: 5})
    except ImportError:
        pass

    results = {}
    os.makedirs(MODELS_DIR, exist_ok=True)

    for name, model in models_config.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc  = accuracy_score (y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score   (y_test, y_pred, zero_division=0)
        f1   = f1_score       (y_test, y_pred, zero_division=0)
        roc  = roc_auc_score  (y_test, y_prob)

        cm_img   = _cm_image(y_test, y_pred, name)
        feat_img = _feat_importance_image(model, feature_cols, name)

        safe = name.lower().replace(' ', '_')
        joblib.dump(model, os.path.join(MODELS_DIR, f'{safe}.pkl'))

        results[name] = dict(
            accuracy  = round(acc  * 100, 2),
            precision = round(prec * 100, 2),
            recall    = round(rec  * 100, 2),
            f1        = round(f1   * 100, 2),
            roc_auc   = round(roc  * 100, 2),
            confusion_matrix_img   = cm_img,
            feature_importance_img = feat_img,
            model_file = safe,
        )

    # Prefer CatBoost as production model if it's within 3% F1 of the best
    best_f1_name = max(results, key=lambda k: results[k]['f1'])
    best_f1      = results[best_f1_name]['f1']

    if 'CatBoost' in results and results['CatBoost']['f1'] >= best_f1 - 3.0:
        best_name = 'CatBoost'
    else:
        best_name = best_f1_name

    best_model = models_config[best_name]
    joblib.dump(best_model,   os.path.join(MODELS_DIR, 'best_model.pkl'))
    joblib.dump(feature_cols, os.path.join(MODELS_DIR, 'feature_cols.pkl'))

    meta = {k: {kk: vv for kk, vv in v.items()
                if kk not in ('confusion_matrix_img', 'feature_importance_img')}
            for k, v in results.items()}
    meta['best_model']   = best_name
    meta['feature_cols'] = feature_cols
    with open(os.path.join(MODELS_DIR, 'results.json'), 'w') as f:
        json.dump(meta, f)

    return results, best_name, df


# -- Dashboard stats -----------------------------------------------------------

def get_dataset_stats():
    df = load_and_merge_data()
    total          = len(df)
    dropout_count  = int(df['dropout'].sum())
    retained_count = total - dropout_count

    dept = (df.groupby('department')['dropout']
              .agg(['sum', 'count'])
              .rename(columns={'sum': 'dropout_count', 'count': 'total'}))
    dept['rate'] = (dept['dropout_count'] / dept['total'] * 100).round(1)
    dept_stats = dept.reset_index().to_dict('records')

    emotion_means = (df[['joy', 'sadness', 'anger', 'anxiety', 'neutral']]
                     .mean().mul(100).round(1).to_dict())

    risk_data = []
    best_pkl = os.path.join(MODELS_DIR, 'best_model.pkl')
    if os.path.exists(best_pkl):
        model        = joblib.load(best_pkl)
        feature_cols = joblib.load(os.path.join(MODELS_DIR, 'feature_cols.pkl'))
        X            = df[feature_cols].fillna(0)
        probs        = model.predict_proba(X)[:, 1]
        df['dropout_prob'] = probs
        df['risk_level']   = df['dropout_prob'].apply(
            lambda p: 'High Risk' if p > 0.7 else
                      ('Medium Risk' if p > 0.4 else 'Low Risk'))
        cols = ['student_id', 'department', 'cgpa', 'attendance',
                'dropout_prob', 'risk_level', 'dropout', 'age', 'year']
        risk_data = df[cols].to_dict('records')
        for r in risk_data:
            r['dropout_prob'] = round(r['dropout_prob'] * 100, 1)

    activity_avg = {
        'webinar':       round(df['webinar_activity'].mean() * 100, 1)
                         if 'webinar_activity' in df else 0,
        'entertainment': round(df['entertainment_activity'].mean() * 100, 1)
                         if 'entertainment_activity' in df else 0,
        'social':        round(df['social_activity'].mean() * 100, 1)
                         if 'social_activity' in df else 0,
    }

    # NLP post stats (if available)
    nlp_stats = {}
    if 'post_stress_score' in df.columns:
        nlp_stats = {
            'avg_post_stress':   round(df['post_stress_score'].mean() * 100, 1),
            'avg_post_joy':      round(df['post_joy_score'].mean() * 100, 1),
            'avg_post_academic': round(df['post_academic_score'].mean() * 100, 1),
            'avg_post_social':   round(df['post_social_score'].mean() * 100, 1),
        }

    return dict(
        total          = total,
        dropout_count  = dropout_count,
        retained_count = retained_count,
        dropout_rate   = round(dropout_count / total * 100, 1),
        dept_stats     = dept_stats,
        emotion_means  = emotion_means,
        risk_data      = risk_data,
        avg_cgpa       = round(df['cgpa'].mean(), 2),
        avg_attendance = round(df['attendance'].mean(), 1),
        activity_avg   = activity_avg,
        nlp_stats      = nlp_stats,
    )


# -- Single-student prediction -------------------------------------------------

def predict_student(data: dict):
    model        = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, 'feature_cols.pkl'))

    row = {col: 0 for col in feature_cols}
    row.update({
        'age':                    float(data.get('age', 20)),
        'cgpa':                   float(data.get('cgpa', 6.0)),
        'attendance':             float(data.get('attendance', 75)),
        'year':                   int(data.get('year', 2)),
        'gender_enc':             1 if data.get('gender') == 'Male' else 0,
        'hostel_enc':             1 if data.get('hostel')  == 'Yes' else 0,
        'scholarship_enc':        1 if data.get('scholarship') == 'Yes' else 0,
        'joy':                    float(data.get('joy',       0.3)),
        'sadness':                float(data.get('sadness',   0.2)),
        'anger':                  float(data.get('anger',     0.15)),
        'anxiety':                float(data.get('anxiety',   0.2)),
        'neutral':                float(data.get('neutral',   0.15)),
        'webinar_activity':       float(data.get('webinar_activity',       0.5)),
        'entertainment_activity': float(data.get('entertainment_activity', 0.5)),
        'social_activity':        float(data.get('social_activity',        0.5)),
        'daily_posts':            float(data.get('daily_posts',    5)),
        'avg_screen_time':        float(data.get('avg_screen_time', 5)),
        'login_frequency':        float(data.get('login_frequency', 10)),
        'pop':        float(data.get('pop',        0.2)),
        'rock':       float(data.get('rock',       0.2)),
        'rap':        float(data.get('rap',        0.2)),
        'classical':  float(data.get('classical',  0.2)),
        'electronic': float(data.get('electronic', 0.2)),
        'educational_space': float(data.get('educational_space', 0.5)),
        'party_scene':       float(data.get('party_scene',       0.2)),
        'travel_scene':      float(data.get('travel_scene',      0.2)),
        'sports_scene':      float(data.get('sports_scene',      0.2)),
        'lab_scene':         float(data.get('lab_scene',         0.3)),
    })
    dept_key = f"dept_{data.get('department', 'CSE')}"
    if dept_key in row:
        row[dept_key] = 1

    X    = pd.DataFrame([row])[feature_cols].fillna(0)
    prob = model.predict_proba(X)[0][1]

    from .utils import classify_risk
    risk = classify_risk(prob)

    factors = []
    if float(data.get('attendance', 75)) < 65:
        factors.append('Low class attendance (< 65%)')
    if float(data.get('cgpa', 6.0)) < 5.0:
        factors.append('Low academic performance (CGPA < 5.0)')
    if float(data.get('anxiety', 0.2)) > 0.5:
        factors.append('Elevated anxiety levels')
    if float(data.get('sadness', 0.2)) > 0.5:
        factors.append('High sadness indicators')
    if float(data.get('entertainment_activity', 0.5)) > 0.7:
        factors.append('High entertainment screen time')
    if float(data.get('webinar_activity', 0.5)) < 0.3:
        factors.append('Low academic engagement (webinars)')
    if float(data.get('party_scene', 0.2)) > 0.5:
        factors.append('Frequent social party scenes in profile')
    if float(data.get('avg_screen_time', 5)) > 10:
        factors.append('Excessive daily screen time')
    if data.get('scholarship') == 'No' and float(data.get('cgpa', 6)) < 6:
        factors.append('No scholarship support with low CGPA')
    if not factors:
        factors = ['All indicators within normal parameters']

    return dict(probability=round(prob * 100, 1), risk_level=risk, factors=factors)


# -- Friend graph with community detection -------------------------------------

def get_graph_stats(limit=80):
    friends_path = os.path.join(DATASET_DIR, 'friends_graph.csv')
    if not os.path.exists(friends_path):
        return {}
    try:
        import networkx as nx
        from networkx.algorithms import community as nx_comm

        friends = pd.read_csv(friends_path).head(limit * 5)
        G = nx.from_pandas_edgelist(friends, 'student_id', 'friend_id')

        degrees     = dict(G.degree())
        degree_vals = list(degrees.values())
        isolated    = [n for n, d in degrees.items() if d == 0]
        top_nodes   = sorted(degrees, key=degrees.get, reverse=True)[:10]

        # Community detection (Greedy Modularity)
        try:
            communities_raw = list(
                nx_comm.greedy_modularity_communities(G))
            community_map = {}
            for cid, cmembers in enumerate(communities_raw):
                for node in cmembers:
                    community_map[str(node)] = cid
            num_communities = len(communities_raw)
        except Exception:
            community_map = {}
            num_communities = 0

        # Betweenness centrality (social influence)
        try:
            betweenness = nx.betweenness_centrality(G, normalized=True,
                                                    endpoints=False)
            top_influencers = sorted(betweenness, key=betweenness.get,
                                     reverse=True)[:10]
            top_influencers = [{'id': str(n),
                                 'centrality': round(betweenness[n], 4)}
                               for n in top_influencers]
        except Exception:
            top_influencers = []

        nodes_list = [
            {
                'id':          str(n),
                'connections': degrees[n],
                'community':   community_map.get(str(n), 0),
            }
            for n in list(G.nodes())[:limit]
        ]
        edges_list = [
            {'source': str(u), 'target': str(v)}
            for u, v in list(G.edges())[:limit * 2]
        ]

        return dict(
            num_nodes        = G.number_of_nodes(),
            num_edges        = G.number_of_edges(),
            isolated_count   = len(isolated),
            avg_degree       = round(sum(degree_vals) / len(degree_vals), 2)
                               if degree_vals else 0,
            top_connected    = top_nodes,
            top_influencers  = top_influencers,
            num_communities  = num_communities,
            nodes            = nodes_list,
            edges            = edges_list,
            community_map    = community_map,
        )
    except Exception as e:
        return {'error': str(e)}
