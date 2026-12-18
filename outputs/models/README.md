# Deney kayıtları

| Klasör | Protokol |
|---|---|
| `cv_protocol/` | **Güncel.** Ayarlar ve eşikler Eğitim içi çapraz doğrulamayla seçilir; Doğrulama yalnızca ölçüm içindir. |
| Diğer klasörler ve `logreg_split_*_metrics.json` | **Eski protokol.** Seçim ve raporlama aynı doğrulama setinde yapıldığı için skorlar iyimser olabilir. Yalnızca geçmiş kaydı olarak tutulur. |

Dört eski dosyada (`logreg_split_*_metrics.json`, `run_20261209_223609`, `run_20261209_223615`)
test metrikleri de vardır. Test seti bundan sonra yalnızca nihai model için bir kez kullanılmalıdır.
