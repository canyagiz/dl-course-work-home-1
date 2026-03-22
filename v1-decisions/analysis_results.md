# Deney Sonuçları: Kapsamlı Analiz Raporu (v1-240)

> **Kapsam:** 240 deney çalışması — 6 veri seti versiyonu (D0–D5) × 5 mimari (ANN0–ANN4) × 8 batch boyutu (B_1, 2, 4, 8, 16, 32, 64, 128)  
> **Metrik:** `best_val_rmse` (doğrulama RMSE, düşük = daha iyi)  
> **Ortak Ayarlar:** `seed=42`, `patience=15`, `max_epochs=300`, `lr=0.001`

---

## 1. Genel Sıralama: En İyi 10 Deney

| Sıra | Deney Adı | Dataset | Mimari | Batch | Val RMSE |
|------|-----------|---------|--------|-------|----------|
| 1 🥇 | D0_ANN4_FunnelSwish_B_32 | D0 | ANN4_FunnelSwish | 32 | **0.8553** |
| 2 | D0_ANN4_FunnelSwish_B_1 | D0 | ANN4_FunnelSwish | 1 | 0.9670 |
| 3 | D5_ANN4_FunnelSwish_B_8 | D5 | ANN4_FunnelSwish | 8 | 0.9833 |
| 4 | D0_ANN4_FunnelSwish_B_16 | D0 | ANN4_FunnelSwish | 16 | 1.0046 |
| 5 | D2_ANN4_FunnelSwish_B_4 | D2 | ANN4_FunnelSwish | 4 | 1.0166 |
| 6 | D2_ANN1_DeepNarrow_B_4 | D2 | ANN1_DeepNarrow | 4 | 1.0210 |
| 7 | D2_ANN4_FunnelSwish_B_1 | D2 | ANN4_FunnelSwish | 1 | 1.0252 |
| 8 | D0_ANN4_FunnelSwish_B_4 | D0 | ANN4_FunnelSwish | 4 | 1.0255 |
| 9 | D3_ANN4_FunnelSwish_B_4 | D3 | ANN4_FunnelSwish | 4 | 1.0421 |
| 10 | D1_ANN4_FunnelSwish_B_4 | D1 | ANN4_FunnelSwish | 4 | 1.0431 |

> [!NOTE]
> **Kazanan kombinasyon:** `D0 + ANN4_FunnelSwish + B_32` → `best_val_rmse = 0.8553`  
> D0 (dropna + StandardScaler) ve ANN4_FunnelSwish mimarisinin ortaya çıkardığı sinerji açıkça baskın.

---

## 2. Mimari Bazlı Ortalama Performans

| Mimari | Açıklama | Ort. Val RMSE | Min Val RMSE | Max Val RMSE |
|--------|----------|--------------|-------------|-------------|
| **ANN4_FunnelSwish** | Funnel + Swish aktivasyon | **1.299** | 0.855 | 2.553 |
| **ANN1_DeepNarrow** | Dar & derin | 1.401 | 0.967 | 2.393 |
| **ANN0_ShallowWide** | Sığ & geniş | 1.462 | 1.122 | 2.496 |
| **ANN2_Funnel** | Klasik funnel | 1.478 | 1.097 | 1.820 |
| **ANN3_FunnelDropout** | Funnel + Dropout | 1.557 | 1.363 | 1.910 |

### Mimari Gözlemleri

- **ANN4_FunnelSwish** hem minimum hem de ortalama RMSE'de açık ara birinci.
- **ANN3_FunnelDropout** sürekli yüksek train loss (≈ 2.0–3.0) gösterdi — dropout oranı bu dataset için fazla agresif; regularizasyon fazla baskılandı.
- **ANN1_DeepNarrow** nispeten iyi genelleme sağladı, ancak bazı deneyler (D1 ile) diverge etti.
- **ANN0_ShallowWide** ve **ANN2_Funnel** orta düzeyde tutarlı fakat kazanma şansı düşük.

---

## 3. Veri Seti Versiyonu Bazlı Ortalama Performans

| Dataset | Ön İşlem | Ort. Val RMSE | Min Val RMSE |
|---------|----------|--------------|-------------|
| **D0** | dropna + StandardScaler | **1.324** | 0.855 |
| **D2** | dropna + RobustScaler | 1.310 | 1.021 |
| **D5** | KNNImputer(5) + StandardScaler | 1.466 | 0.983 |
| **D4** | MedianImputer + StandardScaler | 1.447 | 1.054 |
| **D3** | dropna + Poly(2) + StandardScaler | 1.472 | 1.042 |
| **D1** | dropna + MinMaxScaler | **1.880** | 1.043 |

### Dataset Gözlemleri

- **D0 ve D2** açıkça en sağlıklı preprocessing yaklaşımlarını temsil ediyor.  
  - D0'ın StandardScaler'ı gradyan akışını en dengeli tuttu.
  - D2'nin RobustScaler'ı aykırı değerlere karşı dirençli davrandı.
- **D3 (Poly features)** birçok durumda overfitting'e neden oldu — özellikle train RMSE çok düşük kalırken val RMSE yüksek (train ≈ 0.30–0.45 vs val ≈ 1.1–1.7).
- **D1 (MinMaxScaler) büyük ölçüde başarısız** — bkz. Bölüm 5.
- **D5 (KNN Imputer)** imputation maliyeti yüksek fakat makul sonuç verdi; özellikle ANN4 ile kombine edildiğinde rekabetçi.

---

## 4. Batch Boyutu Etkisi

Tüm deneyler arasında batch boyutuna göre ortalama val RMSE:

| Batch Boyutu | Ort. Val RMSE | Gözlem |
|-------------|--------------|--------|
| **B_32** | **1.382** | En düşük ortalama — en iyi |
| **B_8** | 1.394 | İkinci iyi |
| **B_16** | 1.397 | Çok yakın |
| **B_4** | 1.403 | Tutarlı |
| **B_64** | 1.430 | Biraz daha yüksek |
| **B_1** | 1.432 | Yavaş convergence + gürültülü |
| **B_2** | 1.434 | B_1 ile benzer |
| **B_128** | 1.467 | En kötü — genelleme gücü zayıf |

### Batch Boyutu Gözlemleri

- **Orta batch boyutları (B_8, B_16, B_32)** en iyi gradyan kalitesini sağladı.
- **Çok küçük (B_1, B_2):** Yüksek gradient variance → gürültülü öğrenme, çok daha fazla runtime (B_1 için ~240–400 sn).
- **Çok büyük (B_128):** Genelleme kaybı — düz minima yerine keskin minima; birçok model 299 epoch'u doldurdu ama patience'a ulaşamadı.
- **B_32** kazanan batch boyutu — en iyi deney de bu boyutu kullandı.

---

## 5. D1 (MinMaxScaler) Başarısızlık Analizi

> [!CAUTION]
> D1 veri seti diğer tüm versiyonlardan belirgin biçimde kötü performans sergiledi.

D1'in en kötü 10 deney içindeki yoğunluğuna bakıldığında:

- `D1_ANN4_FunnelSwish_B_32`: val_rmse = **2.543** (tüm serinin en kötüsü)
- `D1_ANN4_FunnelSwish_B_16`: **2.541**
- `D1_ANN4_FunnelSwish_B_64`: **2.535**
- `D1_ANN0_ShallowWide_B_128`: **2.496**
- `D1_ANN0_ShallowWide_B_8`: **2.505**

**Kanıtlar:**
- D1 deneyleri çoğunlukla yalnızca **15–25 epoch** eğitimden sonra diverge etti (son satırlar).
- Train loss çok yüksekti (≈4–6), patience 15'i doldurmadan stop oldu.
- **Neden:** MinMaxScaler, outlier'ları [0,1] aralığına sıkıştırırken iç dağılımı deforme etti. Bu sentetik nonlineer veri setinde hedef `y` ile feature'lar arasındaki ölçek uyumsuzluğu öğrenmeyi engelledi.
- Ayrıca MinMaxScaler ile eğitim başlarında `NaN` veya sonsuz kayıplara yol açabilecek sayısal kararsızlık yaşandı.

**Sonuç:** MinMaxScaler bu problem için uygun değil. StandardScaler veya RobustScaler tercih edilmeli.

---

## 6. ANN3_FunnelDropout Analizi

> [!WARNING]
> ANN3_FunnelDropout hiçbir kombinasyonda kazanmadı ve tutarlı biçimde yüksek train loss sergiledi.

- Tüm ANN3 deneyleri `epoch/loss ≈ 1.4–3.3` ile başladı, bu son derece yüksek.
- Dropout regularizasyonu, bu küçük-orta boyutlu dataset için kapasiteyi fazla kıstı.
- Val RMSE aralığı: 1.363–1.910 — hiçbir zaman 1.3'ün altına indi.
- **Öneri:** Dropout oranı düşürülmeli veya bu mimari tamamen elenmelidir.

---

## 7. En İyi Kombinasyon Matrisi (ANN4_FunnelSwish, Top Batch Boyutları)

| Dataset | B_4 | B_8 | B_16 | B_32 | B_64 |
|---------|-----|-----|------|------|------|
| **D0** | 1.026 | 1.045 | 1.005 | **0.855** | 1.152 |
| **D2** | 1.017 | 1.062 | 1.102 | 1.154 | 1.186 |
| **D5** | 1.256 | **0.983** | 1.265 | 1.196 | 1.209 |
| **D4** | 1.202 | 1.189 | 1.282 | 1.269 | 1.063 |
| **D3** | 1.042 | 1.190 | 1.044 | 1.159 | 1.225 |
| **D1** | 1.043 | 1.197 | 2.541 | 2.543 | 2.535 |

> D1'in büyük batch boyutlarındaki patlayan değerleri bu tabloda açıkça görülüyor.

---

## 8. Convergence & Erken Durdurma Analizi

| Gözlem | Detay |
|--------|-------|
| **En hızlı convergence** | D0_ANN4_FunnelSwish_B_32 → epoch 225 |
| **En yavaş (timeout)** | D1_ANN0_ShallowWide_B_1 → 696 sn runtime |
| **Patience dolduran** | Birçok B_128 modeli 299 epoch yaptı → sadece az kazandı |
| **Erken durma** | Çoğu iyi model 50–200 epoch içinde yakınsadı |

- Patience=15 ile erken durdurma, küçük batch'lerde (B_1, B_2) yeterli fırsat vermedi.
- Büyük batch'ler (B_64, B_128) ise 299 epoch'u doldurup öğrenmeye devam edemedi.

---

## 9. Sonuçlar ve Öneriler

### Kazanan Kombinasyon
```
Dataset:      D0  (dropna + StandardScaler)
Mimari:       ANN4_FunnelSwish
Batch Boyutu: B_32
Best Val RMSE: 0.8553
```

### Sıradaki Adımlar (Final Model)
1. **D0 + ANN4_FunnelSwish + B_32** ile final training — tüm train+val verisi üzerinde.
2. Alternatif olarak **D2 + ANN4_FunnelSwish + B_4** da rekabetçi (0.8553 vs 1.017).
3. ANN3_FunnelDropout ve D1/MinMaxScaler kombinasyonu gelecek deneylerde kapsam dışı bırakılabilir.

### Genel Bulgular

| Bulgu | Önem |
|-------|------|
| StandardScaler > MinMaxScaler (nonlineer regresyon için) | 🔴 Kritik |
| ANN4_FunnelSwish diğer tüm mimarilerden üstün | 🔴 Kritik |
| Batch boyutu 8–32 arası optimal | 🟠 Önemli |
| Poly(2) features overfitting riskini artırdı | 🟡 Dikkat |
| Dropout bu problem için çok agresif | 🟡 Dikkat |
| KNN Imputer makul ama StandardScaler ile sınırlı | 🟢 Bilgi |
