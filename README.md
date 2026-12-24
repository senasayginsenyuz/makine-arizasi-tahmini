# sena-makine-arizasi-tahmini

TRAI bootcamp final projem: AI4I 2020 veri setiyle makine arızası tahmini (kestirimci bakım). Lojistik regresyon, karar ağacı, random forest ve XGBoost denedim; veri dengesiz olduğu için accuracy yerine recall ve f1 üzerinden değerlendirdim. Üzerine öznitelik mühendisliği (sicaklik_farki ve guc değişkenleri), stratified k-fold çapraz doğrulama, GridSearchCV ile hiperparametre araması ve SHAP ile açıklanabilirlik ekledim.

## Sonuçlar

Test verisi 2.000 kayıt, bunların 68'i arıza. Skorlar arıza sınıfı için:

| Model | Recall | F1 |
|---|---|---|
| Lojistik regresyon (balanced) | 0.82 | 0.24 |
| Random forest, ham sütunlar | 0.53 | 0.66 |
| **Random forest, yeni değişkenlerle** | **0.78** | **0.85** |
| XGBoost | 0.76 | 0.83 |
| XGBoost (scale_pos_weight) | 0.81 | 0.81 |

En dengeli sonucu random forest verdi: her 100 arızanın yaklaşık 78'ini yakalıyor. Bu artışı model ayarı değil, eklediğim iki değişken (sicaklik_farki ve guc) sağladı. 5 parçalı çapraz doğrulamada ortalama F1 0.82 (± 0.03).

Defter: makine_arizasi_tahmini.ipynb (Google Colab'da yazdım). Grafikler grafikler/ klasöründe, yazının taslağı medium_yazisi.md dosyasında.

Medium yazısı: https://medium.com/@senasayginsenyuz/makine-ar%C4%B1zas%C4%B1n%C4%B1-%C3%B6nceden-tahmin-edebilir-miyiz-3fd2a64db690?sharedUserId=senasayginsenyuz

Veri seti: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Sena Saygın Şenyüz
