import os
import argparse
import numpy as np
import joblib
from sklearn.neighbors import NeighborhoodComponentsAnalysis as NCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report


def load_split(path):
    blob = np.load(path, allow_pickle=True)
    return blob['X'], blob['y'].astype(int), blob['label_names'].tolist()


def main(pooled_dir: str, out_path: str, n_components: int = 128, rf_trees: int = 400, random_state: int = 42, l2_reg: float = 0.0):
    X_tr, y_tr, label_names = load_split(os.path.join(pooled_dir, 'train.npz'))
    X_va, y_va, _ = load_split(os.path.join(pooled_dir, 'val.npz'))
    X_te, y_te, _ = load_split(os.path.join(pooled_dir, 'test.npz'))

    # NCA (optionally with light L2 if supported by version; else ignored)
    try:
        nca = NCA(n_components=n_components, random_state=random_state, init='pca', max_iter=200, tol=1e-5)
        # Note: scikit-learn may not expose l2_regularization; kept for API parity
        if hasattr(nca, 'l2_regularization'):
            setattr(nca, 'l2_regularization', float(l2_reg))
    except TypeError:
        nca = NCA(n_components=n_components, random_state=random_state, init='pca', max_iter=200)

    X_tr_nca = nca.fit_transform(X_tr, y_tr)
    X_va_nca = nca.transform(X_va)
    X_te_nca = nca.transform(X_te)

    clf = RandomForestClassifier(n_estimators=rf_trees, max_depth=None, class_weight='balanced', random_state=random_state, n_jobs=-1)
    clf.fit(X_tr_nca, y_tr)

    for split_name, Xs, ys in [("val", X_va_nca, y_va), ("test", X_te_nca, y_te)]:
        yp = clf.predict(Xs)
        bal_acc = balanced_accuracy_score(ys, yp)
        print(f"{split_name} balanced acc: {bal_acc:.4f}")
        print(classification_report(ys, yp, target_names=label_names))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump({'nca': nca, 'model': clf, 'label_names': label_names}, out_path)
    print("Saved NCA+RF head to", out_path)


if __name__ == '__main__':
    root = os.path.abspath(__file__).split('/scikit_routes')[0]
    p = argparse.ArgumentParser()
    p.add_argument('--pooled_dir', default=os.path.join(root, 'internal_data/pooled_spec_attn'))
    p.add_argument('--out_path',   default=os.path.join(root, 'models/serm_spec_attn_nca_rf.joblib'))
    p.add_argument('--n_components', type=int, default=128)
    p.add_argument('--rf_trees', type=int, default=400)
    p.add_argument('--l2_reg', type=float, default=0.0)
    args = p.parse_args()
    main(**vars(args))
