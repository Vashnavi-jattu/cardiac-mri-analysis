// Evaluates the random forest exported by scripts/build_web.py. scikit-learn compares float32
// features against float64 thresholds, so features are rounded to float32 first.

export function predictProba(forest, features) {
  const x = forest.features.map((name) => Math.fround(features[name]));
  const total = new Array(forest.classes.length).fill(0);
  for (const t of forest.trees) {
    let node = 0;
    while (t.left[node] !== -1) node = x[t.feature[node]] <= t.threshold[node] ? t.left[node] : t.right[node];
    t.value[node].forEach((p, k) => (total[k] += p));
  }
  return Object.fromEntries(forest.classes.map((c, k) => [c, total[k] / forest.trees.length]));
}
