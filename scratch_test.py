import sys
import os
import traceback

try:
    sys.path.append(r'c:\Users\rajsh\Desktop\Dropout_iq')
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'dropout_system.settings')
    import django
    django.setup()
    
    from predictor.ml_pipeline import get_graph_stats
    import json
    
    res = get_graph_stats(100)
    with open('graph_test_output.json', 'w') as f:
        json.dump(res, f, indent=2)
except Exception as e:
    with open('graph_test_error.txt', 'w') as f:
        f.write(traceback.format_exc())
