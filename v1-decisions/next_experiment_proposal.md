# v2 Deney Seti Önerisi

> **Referans:** v1-240 kazananı → `D0 + ANN4_FunnelSwish + B_32 + Swish + Adam(lr=1e-3)` — val RMSE = **0.855**  
> **Strateji:** "One axis at a time" — her deney kazanandan tek bir eksen farklılaşır. Tek grupta, tek pasajda çalıştırılabilir.

---

## Eleme Gerekçeleri

| Eleman | Neden Elendi |
|--------|-------------|
| **D1 (MinMaxScaler)** | B_8+ batch'lerde %90+ model 15–25 epoch içinde diverge etti; val RMSE ort. 1.88 (diğerleri 1.3–1.5 arası) |
| **ANN3_FunnelDropout** | Train loss ≈ 2.0–3.3 — dropout kapasiteyi aşırı kıstı, hiçbir kombinasyonda kazanamadı |
| **B_1, B_2** | Ortalama runtime 5× arttı (B_1: ~350 sn vs B_32: ~45 sn), performans iyileşmesi yoktu |
| **B_128** | Sharp minima problemi — büyük batch genelleme kaybı, birçok model 299 epoch doldurdu ama plateau'ya girmedi |

## Yeni Eklemeler

| Eleman | Gerekçe |
|--------|---------|
| **D6 (QuantileTransformer)** | Feature dağılımını normal'e zorlar → D0'dan daha temiz gradient beklenir |
| **D7 (PowerTransformer/Yeo-Johnson)** | Skewness ve hedef asimetrisi giderilirse öğrenme kolaylaşır |
| **ANN5 (Funnel + BatchNorm)** | BatchNorm gradient'ları stabilize eder; v1'deki yüksek variance'ı azaltabilir |
| **ANN6 (Deep Funnel 5 katman)** | `[512→256→128→64→32]` — daha fazla kapasite, kazanan'dan daha iyi fit |
| **ANN7 (Residual Funnel)** | Skip connections vanishing gradient'ı engeller; derinlikten faydalanmayı garanti eder |
| **GELU, Mish, ELU** | v1'de aktivasyon hiç değiştirilmedi — Swish optimal mi bilinmiyor |
| **Adam+ReduceLR, AdamW, RAdam** | v1'de sabit lr=1e-3 kullanıldı; bazı modeller 299. epoch'ta hâlâ iniyor |

> `patience` 15 → **20** olarak artırılıyor (D0+ANN4+B32 epoch 210 civarında minimum bulduktan sonra 15 adımda durdu, biraz daha zamana ihtiyacı olabilir)

---

## Tek Grup Deney Tablosu

**Toplam: 40 + 4 yeniden baseline = ~44 deney**  
Naming: `{D}_{ANN}_{ACT}_{OPT}_B{batch}`

| # | Dataset | ANN | Batch | Aktivasyon | Optimizer | Değişen Eksen |
|---|---------|-----|-------|-----------|-----------|--------------|
| 1 | D0 | ANN4_FunnelSwish | B_16 | Swish | Adam | Batch |
| **2** | **D0** | **ANN4_FunnelSwish** | **B_32** | **Swish** | **Adam** | **✅ KAZANAN (yeniden)** |
| 3 | D0 | ANN4_FunnelSwish | B_8 | Swish | Adam | Batch |
| 4 | D0 | ANN4_FunnelSwish | B_64 | Swish | Adam | Batch |
| — | — | — | — | — | — | — |
| 5 | **D2** | ANN4_FunnelSwish | B_16 | Swish | Adam | Dataset |
| 6 | **D2** | ANN4_FunnelSwish | B_32 | Swish | Adam | Dataset |
| 7 | **D6** | ANN4_FunnelSwish | B_16 | Swish | Adam | Dataset (yeni) |
| 8 | **D6** | ANN4_FunnelSwish | B_32 | Swish | Adam | Dataset (yeni) |
| 9 | **D7** | ANN4_FunnelSwish | B_16 | Swish | Adam | Dataset (yeni) |
| 10 | **D7** | ANN4_FunnelSwish | B_32 | Swish | Adam | Dataset (yeni) |
| — | — | — | — | — | — | — |
| 11 | D0 | **ANN5_FunnelBN** | B_16 | Swish | Adam | ANN |
| 12 | D0 | **ANN5_FunnelBN** | B_32 | Swish | Adam | ANN |
| 13 | D0 | **ANN6_DeepFunnel** | B_16 | Swish | Adam | ANN |
| 14 | D0 | **ANN6_DeepFunnel** | B_32 | Swish | Adam | ANN |
| 15 | D0 | **ANN7_ResidualFunnel** | B_16 | Swish | Adam | ANN |
| 16 | D0 | **ANN7_ResidualFunnel** | B_32 | Swish | Adam | ANN |
| — | — | — | — | — | — | — |
| 17 | D0 | ANN4_FunnelSwish | B_16 | **GELU** | Adam | Aktivasyon |
| 18 | D0 | ANN4_FunnelSwish | B_32 | **GELU** | Adam | Aktivasyon |
| 19 | D0 | ANN4_FunnelSwish | B_16 | **Mish** | Adam | Aktivasyon |
| 20 | D0 | ANN4_FunnelSwish | B_32 | **Mish** | Adam | Aktivasyon |
| 21 | D0 | ANN4_FunnelSwish | B_16 | **ELU** | Adam | Aktivasyon |
| 22 | D0 | ANN4_FunnelSwish | B_32 | **ELU** | Adam | Aktivasyon |
| — | — | — | — | — | — | — |
| 23 | D0 | ANN4_FunnelSwish | B_16 | Swish | **Adam+ReduceLR** | Optimizer |
| 24 | D0 | ANN4_FunnelSwish | B_32 | Swish | **Adam+ReduceLR** | Optimizer |
| 25 | D0 | ANN4_FunnelSwish | B_16 | Swish | **AdamW** | Optimizer |
| 26 | D0 | ANN4_FunnelSwish | B_32 | Swish | **AdamW** | Optimizer |
| 27 | D0 | ANN4_FunnelSwish | B_16 | Swish | **RAdam** | Optimizer |
| 28 | D0 | ANN4_FunnelSwish | B_32 | Swish | **RAdam** | Optimizer |
| — | — | — | — | — | — | — |
| 29 | D0 | **ANN5_FunnelBN** | B_16 | **GELU** | Adam | ANN × Aktivasyon |
| 30 | D0 | **ANN5_FunnelBN** | B_32 | **GELU** | Adam | ANN × Aktivasyon |
| 31 | D0 | **ANN6_DeepFunnel** | B_16 | Swish | **Adam+ReduceLR** | ANN × Optimizer |
| 32 | D0 | **ANN6_DeepFunnel** | B_32 | Swish | **Adam+ReduceLR** | ANN × Optimizer |
| 33 | **D2** | **ANN5_FunnelBN** | B_16 | Swish | Adam | Dataset × ANN |
| 34 | **D2** | **ANN5_FunnelBN** | B_32 | Swish | Adam | Dataset × ANN |
| 35 | **D6** | **ANN5_FunnelBN** | B_32 | Swish | Adam | Dataset × ANN (yeni) |
| 36 | **D7** | **ANN5_FunnelBN** | B_32 | Swish | Adam | Dataset × ANN (yeni) |
| — | — | — | — | — | — | — |
| 37 | D0 | ANN4_FunnelSwish | B_32 | **Mish** | **Adam+ReduceLR** | En iyi act × opt cross |
| 38 | D0 | ANN4_FunnelSwish | B_32 | **GELU** | **AdamW** | Aktivasyon × Optimizer |
| 39 | D0 | **ANN6_DeepFunnel** | B_32 | **GELU** | **Adam+ReduceLR** | ANN × Act × Opt |
| 40 | D0 | **ANN7_ResidualFunnel** | B_32 | **GELU** | **Adam+ReduceLR** | ANN × Act × Opt |

**Toplam: 40 deney**

---

## Sabitler

| Parametre | Değer |
|-----------|-------|
| `seed` | 42 |
| `epochs` | 300 |
| `patience` | **20** (v1'den 15→20) |
| `input_dim` | 5 |

---

## W&B Naming Convention

```
{Dataset}_{ANN}_{ACT}_{OPT}_B{batch}
Örnek: D0_ANN5FunnelBN_GELU_AdamReduceLR_B32
```

---

## Beklenen Kazananlar

| Eksen | Hipotez | Kanıt |
|-------|---------|-------|
| ANN | ANN5_FunnelBN > ANN4 | v1'de gradient instability bulgusu |
| Dataset | D6 ≈ D0 veya üstün | StandardScaler zaten iyi ama Quantile daha iyi normal'e iter |
| Aktivasyon | GELU veya Mish ≈ Swish | Smooth gradient ortak özellik |
| Optimizer | Adam+ReduceLR > Adam (sabit) | Plateau modeli erken durdurdu |


