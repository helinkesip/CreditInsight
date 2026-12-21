"""Filesystem layout and compatibility for recorded source provenance."""
from hashlib import file_digest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parents[3]
NOTEBOOK_DIR = ROOT / "notebooks/CreditScore_Models/XGBoost"

# Map only the exact import/path-only migration to the identity used when checkpoints were saved.
# Further source edits use their actual digest and invalidate the affected checkpoint normally.
_MIGRATED = {
    'src/credit_insight/experiments/xgboost/alternative_loss_functions.py': (
        'notebooks/CreditScore_Models/XGBoost/alternative_loss_functions.py',
        '305b4634990b2d9295ad6c4c17ee10f56b7108d51ce6b7aee4ea748723bb625f',
        '02e4a206235fde00af181cc1fe2e2d9015c7450b5df06fbeedaa67894b989101',
    ),
    'src/credit_insight/experiments/xgboost/class_preserving_reweighting.py': (
        'notebooks/CreditScore_Models/XGBoost/class_preserving_reweighting.py',
        'aa06a11b65135254abe07d640434b8402dcb71443f97bf7b0c4c4fe1cccfdef0',
        'd5ae15c0c8d143df9a266afbe7d1b77d298146c995dd5d2b2a253231cce006e2',
    ),
    'src/credit_insight/experiments/xgboost/decision_optimization.py': (
        'notebooks/CreditScore_Models/XGBoost/decision_optimization.py',
        '617ee92cd9948107a6ab0c1397677d33740130397ff5175c4f26a49aa63e79ec',
        '10a0d85210d14cad409d4a6eb6fd9ed45fc71fe3a10de7570ad53ac27494df9c',
    ),
    'src/credit_insight/experiments/xgboost/feature_redundancy_importance.py': (
        'notebooks/CreditScore_Models/XGBoost/feature_redundancy_importance.py',
        'bb725b9842e6093a64ad282e54508c8209f60bee39e1ae6a077324314aa2c49f',
        '7d627a9d47e5f950883d153d5d13f6e8dfa01c88593096997bd4160bc5389be9',
    ),
    'src/credit_insight/experiments/xgboost/final_model_inference.py': (
        'notebooks/CreditScore_Models/XGBoost/final_model_inference.py',
        'e028ac3852ced67865dad8b04302337af73b0e9cec23364e8f5fcda2bccc9d5c',
        '7dd61b0e86e9b08e496fec8a8cf0aff9c997d3e3729d1f0dd89576a30ecd2876',
    ),
    'src/credit_insight/experiments/xgboost/final_model_training.py': (
        'notebooks/CreditScore_Models/XGBoost/final_model_training.py',
        'f93190c74c5f6a81ac1e134a0c9236d7c5b6f49697cf173d77871a0f95dc6823',
        'e8903a3f204359c21a7aabc47bdd8f086ba1616b893ee9516f4aadb10dc52246',
    ),
    'src/credit_insight/experiments/xgboost/hard_example_reweighting.py': (
        'notebooks/CreditScore_Models/XGBoost/hard_example_reweighting.py',
        '15a1300e24311c95c2fcd9e2336e400c32187c55dbc9c36bf4d09ad222701e55',
        'c7dad55ae7178fb5df3d1706e0fd049398e7ef72a994fcf1572127bf1012458a',
    ),
    'src/credit_insight/experiments/xgboost/holdout_test_evaluation.py': (
        'notebooks/CreditScore_Models/XGBoost/holdout_test_evaluation.py',
        '26c2849cf6b0956572c54618878cd933b87fdc51c2f8d296bc1426cd39454ad2',
        'be6ddd0247878877718b62293471b3c52b9cc709d80839f585ed2e4ba9378388',
    ),
    'src/credit_insight/experiments/xgboost/hyperparameter_optimization.py': (
        'notebooks/CreditScore_Models/XGBoost/hyperparameter_optimization.py',
        '4e07e3a227af0716c1c4aad5fbc91f90ac6b371b6ed189d2549e58aa807b7a70',
        '3d3122eb1821963d4f5b284ba939b20c3fc03e4630d9e7171d47a548aa502f5d',
    ),
    'src/credit_insight/experiments/xgboost/nested_feature_selection.py': (
        'notebooks/CreditScore_Models/XGBoost/nested_feature_selection.py',
        '23488adbff0c5ba6736dd992c4849a42417ff2980d5155ad4047b4b3f3fccebd',
        '2622dfdb167995446baf5ec0dd8e46881c45153bb51b321d4a6e30e4633a598b',
    ),
    'src/credit_insight/experiments/xgboost/shap_explainability.py': (
        'notebooks/CreditScore_Models/XGBoost/shap_explainability.py',
        'a3c8de64ff49b13a8c749b090e13a17986a9b7bc61024cfd952c8cc3c6290dea',
        '6cc8d238d705a804da6819bd9f89c910dd567e1aa8ed2e450a425a7d70f8940f',
    ),
    'src/credit_insight/experiments/xgboost/systematic_error_shap.py': (
        'notebooks/CreditScore_Models/XGBoost/systematic_error_shap.py',
        '6b44a43c3e3e249ca36df12356f28b58fde5f88bc07a7798336ad10214805a9f',
        '78bea0d76f4da9763bddab63e35e351075bb296b2940555261373b0e816101d2',
    ),
    'src/credit_insight/experiments/xgboost/temporal_credit_features.py': (
        'notebooks/CreditScore_Models/XGBoost/temporal_credit_features.py',
        '330d4de100965bd523105aee2a758cecf330a74ed4f3cd02a73145d0a6ffeda0',
        '330d4de100965bd523105aee2a758cecf330a74ed4f3cd02a73145d0a6ffeda0',
    ),
    'src/credit_insight/experiments/xgboost/validation_evaluation.py': (
        'notebooks/CreditScore_Models/XGBoost/validation_evaluation.py',
        '5d4e0ca4acb172762ddd59beb1346f0dd2749951becaca3049deda7084dbd3ae',
        '1e28a3ca55515d59dbc65302952c4345d7d93ee0c69f038fc96bdb61319cdcc8',
    ),
    'notebooks/CreditScore_Models/XGBoost/09_XGBoost_Updated_Preprocessing.ipynb': (
        'notebooks/CreditScore_Models/XGBoost/09_XGBoost_Updated_Preprocessing.ipynb',
        'f596b89c751258c0ce7e42a8f333b05c53b1a73ad7a5747f64ba293a4f3fcd8c',
        'f43e40903298b604f12e6a0b67dccf78089b5822a9a32bd37174182f33f32615',
    ),
}


def source_key(path):
    key = Path(path).resolve().relative_to(ROOT).as_posix()
    return _MIGRATED[key][0] if key in _MIGRATED else key


def source_sha(path):
    path = Path(path)
    with path.open("rb") as stream:
        current = file_digest(stream, "sha256").hexdigest()
    try:
        key = path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return current
    entry = _MIGRATED.get(key)
    return entry[1] if entry and current == entry[2] else current
