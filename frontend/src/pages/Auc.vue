<script setup>
// Results for section 5 (Dataset) of the brief: classification accuracy on val/test and ROC/AUC on
// verification_pairs_val.txt. Static numbers copied from the saved outputs of ml/face_recognition/
// 01_train_classification.ipynb and 03_evaluate_verification.ipynb (works without the backend).
// Re-copy them, and assets/auc_roc.png, if the notebooks are run again.
import rocImage from '../assets/auc_roc.png'

const TILES = [
  { label: 'AUC · all pairs', value: '0.954', sub: 'triplet, 8,805 pairs' },
  { label: 'AUC · holdout', value: '0.954', sub: 'triplet, 3,314 pairs' },
  { label: 'Test accuracy', value: '72.4%', sub: 'classification, top-1' },
  { label: 'Identities', value: '4,000', sub: '372,057 training images' },
]
// "selected": the model and metric the app uses.
const VERIFICATION = [
  { model: 'Classification', metric: 'Cosine', full: '0.7924', holdout: '0.8089', threshold: '≥ 0.569', tar: '26.8%', far: '2.42%' },
  { model: 'Classification', metric: 'Euclidean', full: '0.7924', holdout: '0.8089', threshold: '≤ 0.928', tar: '26.8%', far: '2.42%' },
  { model: 'Triplet loss', metric: 'Cosine', full: '0.9537', holdout: '0.9545', threshold: '≥ 0.525', tar: '54.1%', far: '1.99%', selected: true },
  { model: 'Triplet loss', metric: 'Euclidean', full: '0.9537', holdout: '0.9545', threshold: '≤ 0.974', tar: '54.1%', far: '1.99%' },
]
const ACCURACY = [
  { split: 'val_data', images: '8,000', top1: '72.2%', top5: '85.1%' },
  { split: 'test_data', images: '7,998', top1: '72.4%', top5: '85.4%' },
]
const DATASET = [
  { data: 'classification_data/train_data', use: 'Trains both the classification and the triplet model', size: '372,057 images after the audit, 4,000 identities' },
  { data: 'classification_data/val_data', use: 'Classification validation accuracy; triplet checkpoint selection', size: '8,000 images' },
  { data: 'classification_data/test_data', use: 'Classification test accuracy', size: '7,998 images (2 duplicates excluded)' },
  { data: 'verification_data/ + verification_pairs_val.txt', use: 'ROC / AUC, threshold and model choice', size: '8,805 pairs: 3,137 calibration, 3,314 holdout' },
]
</script>

<template>
  <div class="page">
    <header class="topbar">
      <h1>AUC Report</h1>
      <span class="muted">Face verification · Kaggle dataset</span>
    </header>

    <div class="stats">
      <div v-for="t in TILES" :key="t.label" class="card stat">
        <div class="stat-label">{{ t.label }}</div>
        <div class="stat-value">{{ t.value }}</div>
        <div class="muted small">{{ t.sub }}</div>
      </div>
    </div>

    <section class="card roster">
      <header class="card-head"><h2>Verification on verification_pairs_val.txt</h2></header>
      <div class="table-scroll">
        <table>
          <thead>
            <tr><th>Model</th><th>Metric</th><th>AUC all pairs</th><th>AUC holdout</th><th>Threshold</th><th>Holdout TAR</th><th>Holdout FAR</th></tr>
          </thead>
          <tbody>
            <tr v-for="r in VERIFICATION" :key="r.model + r.metric" :class="{ selected: r.selected }">
              <td><strong>{{ r.model }}</strong><span v-if="r.selected" class="yesno yes">Used by the app</span></td>
              <td>{{ r.metric }}</td>
              <td>{{ r.full }}</td>
              <td>{{ r.holdout }}</td>
              <td class="mono">{{ r.threshold }}</td>
              <td>{{ r.tar }}</td>
              <td>{{ r.far }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="muted small note">Cosine and Euclidean give the same AUC: the embeddings have unit length, so both rank every pair
        identically. All pairs includes the calibration pairs used to choose the threshold; the holdout was scored once, afterwards.
        TAR = same-person pairs accepted, FAR = different-person pairs accepted.</p>
    </section>

    <section class="card roster">
      <header class="card-head"><h2>ROC curves</h2></header>
      <img class="roc" :src="rocImage"
        alt="ROC curves on all 8,805 pairs and on the holdout. Triplet loss (AUC 0.954) is well above classification (0.79 to 0.81); cosine and Euclidean curves coincide." />
    </section>

    <section class="card roster">
      <header class="card-head"><h2>Classification accuracy</h2></header>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Split</th><th>Images</th><th>Top-1</th><th>Top-5</th></tr></thead>
          <tbody>
            <tr v-for="r in ACCURACY" :key="r.split">
              <td class="mono">{{ r.split }}</td><td>{{ r.images }}</td><td>{{ r.top1 }}</td><td>{{ r.top5 }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="muted small note">ResNet-18, 128 × 128 input, epoch 18.</p>
    </section>

    <section class="card roster">
      <header class="card-head"><h2>Dataset</h2></header>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Data</th><th>Used for</th><th>Size</th></tr></thead>
          <tbody>
            <tr v-for="r in DATASET" :key="r.data">
              <td class="mono">{{ r.data }}</td><td>{{ r.use }}</td><td>{{ r.size }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
tr.selected { background: var(--yellow-soft); }
td .yesno { margin-left: var(--space-2); white-space: nowrap; }
.note { margin: var(--space-3) var(--space-4) var(--space-2); }
/* The figure has a white background of its own. */
.roc { display: block; width: 100%; max-width: 1200px; height: auto; margin: 0 auto var(--space-2); }
</style>
