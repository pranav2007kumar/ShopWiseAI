"""Local SHAP and LIME attribution for saved three-class transformer models.

ABSA explanations perturb the sentence while keeping the aspect term fixed.
They explain a class probability, not the rule-based product verdict.
"""
from pathlib import Path
import hashlib
import time
import numpy as np

LABELS = ('negative', 'neutral', 'positive')
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = {
    'sentiment': ROOT/'models/notebook-2-v3/distilbert-sentiment',
    'absa': ROOT/'models/notebook-3-v3/distilbert-absa',
}


def normalized_labels(id2label):
    """Reject unknown/duplicate labels instead of explaining the wrong class."""
    if len(id2label) != 3:
        raise ValueError('Expected exactly three sentiment classes')
    aliases = {f'label_{i}': label for i, label in enumerate(LABELS)}
    order = []
    for i in range(3):
        raw = str(id2label.get(i, id2label.get(str(i), ''))).lower()
        order.append(aliases.get(raw, raw))
    if set(order) != set(LABELS):
        raise ValueError(f'Expected exactly three sentiment classes, got {order}')
    return [order.index(label) for label in LABELS]


class TransformerExplainer:
    def __init__(self, task='sentiment', model_dir=None, *, device='cpu', batch_size=32):
        if task not in DEFAULT_MODELS:
            raise ValueError('task must be sentiment or absa')
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.task = task
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODELS[task]
        if not (self.model_dir/'model.safetensors').is_file():
            raise FileNotFoundError(f'Missing trained weights: {self.model_dir}')
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from src.checkpoints import restore_classification_checkpoint
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
        self.restore_audit = restore_classification_checkpoint(self.model, self.model_dir)
        self.model = self.model.to(device).eval()
        self.device = device
        self.batch_size = batch_size
        self.max_length = 192 if task == 'sentiment' else 128
        self.output_order = normalized_labels(self.model.config.id2label)
        self.predicted_texts = 0

    def predict_proba(self, texts, *, aspect=None):
        if self.task == 'absa' and (not isinstance(aspect, str) or not aspect.strip()):
            raise ValueError('ABSA requires a fixed, nonempty aspect term')
        if self.task == 'sentiment' and aspect is not None:
            raise ValueError('Overall sentiment does not take an aspect term')
        texts = [texts] if isinstance(texts, str) else list(texts)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError('texts must contain strings')
        if not texts:
            return np.empty((0, 3), dtype=float)
        import torch
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start+self.batch_size]
                pairs = [aspect]*len(batch) if self.task == 'absa' else None
                encoded = self.tokenizer(batch, pairs, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors='pt').to(self.device)
                values = torch.softmax(self.model(**encoded).logits.float(), dim=-1).cpu().numpy()
                batches.append(values[:, self.output_order])
        self.predicted_texts += len(texts)
        result = np.concatenate(batches)
        if not np.isfinite(result).all() or not np.allclose(result.sum(axis=1), 1, atol=1e-6):
            raise RuntimeError('Model returned invalid class probabilities')
        return result

    def validate_input(self, text, aspect=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Explain a nonempty review or sentence')
        if self.task == 'absa' and (not isinstance(aspect, str) or not aspect.strip()):
            raise ValueError('ABSA requires a fixed, nonempty aspect term')
        if self.task == 'sentiment' and aspect is not None:
            raise ValueError('Overall sentiment does not take an aspect term')
        ids = self.tokenizer(text, aspect, truncation=False)['input_ids']
        if len(ids) > self.max_length:
            raise ValueError(f'Input exceeds {self.max_length} tokens; select a shorter sentence for attribution. '
                             'Silent truncation can change the meaning of perturbation explanations.')

    def explain(self, text, *, aspect=None, method='both', max_evals=128,
                lime_samples=512, lime_features=12, seed=42):
        if method not in ('shap', 'lime', 'both'):
            raise ValueError('method must be shap, lime or both')
        if max_evals < 4 or lime_samples < 50 or lime_features < 1:
            raise ValueError('Use max_evals >= 4, lime_samples >= 50 and positive lime_features')
        self.validate_input(text, aspect)
        predict = lambda values: self.predict_proba(values, aspect=aspect)
        probability = predict([text])[0]
        label_id = int(probability.argmax())
        result = {'task':self.task, 'text':text, 'fixed_aspect':aspect,
                  'model_path':str(self.model_dir), 'device':self.device,
                  'class_order':list(LABELS), 'predicted_class':LABELS[label_id],
                  'probabilities':{label:float(probability[i]) for i,label in enumerate(LABELS)},
                  'explained_class':LABELS[label_id], 'strict_restore':self.restore_audit,
                  'scope':'Local model probability attribution; not product-verdict attribution or proof of correctness.'}
        if method in ('shap','both'):
            import shap
            start = time.perf_counter()
            masker = shap.maskers.Text(self.tokenizer, mask_token=self.tokenizer.mask_token,
                                       collapse_mask_token=False)
            explainer = shap.PartitionExplainer(predict, masker, output_names=list(LABELS))
            values = explainer([text], max_evals=max_evals, batch_size=self.batch_size, silent=True)
            attribution = np.asarray(values.values[0], dtype=float)
            baseline = np.asarray(values.base_values[0], dtype=float)
            reconstructed = baseline + attribution.sum(axis=0)
            residual = reconstructed - probability
            if not np.allclose(reconstructed, probability, atol=2e-5):
                raise RuntimeError(f'SHAP reconstruction differs from original prediction: {residual}')
            result['shap'] = {'method':'Partition SHAP (hierarchical Owen values)',
                'units':'Class-probability contributions', 'mask_token':self.tokenizer.mask_token,
                'collapse_mask_token':False, 'max_evals':max_evals,
                'baseline':baseline.tolist(), 'reconstructed_probability':reconstructed.tolist(),
                'additivity_residual':residual.tolist(),
                'seconds':time.perf_counter()-start,
                'features':[{'index':i,'token':str(token),'weight':float(attribution[i,label_id]),
                             'all_class_weights':attribution[i].tolist()}
                            for i,token in enumerate(values.data[0])]}
        if method in ('lime','both'):
            from lime.lime_text import LimeTextExplainer
            start = time.perf_counter()
            explainer = LimeTextExplainer(class_names=list(LABELS), bow=False,
                mask_string=self.tokenizer.mask_token, random_state=seed)
            values = explainer.explain_instance(text, predict, labels=(label_id,),
                num_features=lime_features, num_samples=lime_samples)
            features = [{'index':int(i), 'token':str(values.domain_mapper.indexed_string.word(i)),
                         'weight':float(weight)} for i,weight in values.as_map()[label_id]]
            surrogate = float(np.asarray(values.local_pred).reshape(-1)[0])
            result['lime'] = {'method':'LIME text with position-specific words',
                'units':'Local surrogate probability coefficients', 'seed':seed,
                'samples':lime_samples, 'num_features':lime_features,
                'mask_token':self.tokenizer.mask_token, 'aspect_perturbed':False,
                'local_r_squared':float(values.score), 'intercept':float(values.intercept[label_id]),
                'surrogate_prediction':surrogate,
                'original_prediction_residual':surrogate-float(probability[label_id]),
                'seconds':time.perf_counter()-start, 'features':features}
        return result

    def weights_sha256(self):
        digest = hashlib.sha256()
        with (self.model_dir/'model.safetensors').open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                digest.update(block)
        return digest.hexdigest()
