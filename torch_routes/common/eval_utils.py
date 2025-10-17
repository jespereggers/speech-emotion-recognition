# /home/jesper/vocal-emo-classifiers/torch_routes/common/eval_utils.py
from sklearn.metrics import classification_report, balanced_accuracy_score

def evaluate_predictions(y_true, y_pred, label_names):
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=label_names)
    return bal_acc, report
