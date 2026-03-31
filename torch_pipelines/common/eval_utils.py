# /home/jesper/vocal-emo-classifiers/torch_pipelines/common/eval_utils.py
from sklearn.metrics import classification_report, balanced_accuracy_score

def evaluate_predictions(y_true, y_pred, label_names):
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    report_text = classification_report(y_true, y_pred, target_names=label_names)
    report_dict = classification_report(y_true, y_pred, target_names=label_names, output_dict=True)
    return bal_acc, report_text, report_dict
