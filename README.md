# 🛒 Perakendede Haftalık Ürün Talebi Tahmini

**MLP, 1D-CNN, RNN, LSTM, GRU ve Attention modellerinin mağaza/departman *embedding*'leriyle karşılaştırılması**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-orange) ![Keras](https://img.shields.io/badge/Keras-3-red) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

> ISE 469 Derin Öğrenmeye Giriş (2026-2027 Güz) dönem projesi.
> Veri: [Walmart Sales Prediction (Kaggle)](https://www.kaggle.com/datasets/divyajeetthakur/walmart-sales-prediction). 45 mağaza, 2660 mağaza-departman serisi, 143 hafta (2010-02 → 2012-10).

---

## 📌 Problem

Walmart mağazalarında her departmanın **gelecek hafta ne kadar satacağını** tahmin ediyoruz. Bu bir **denetimli regresyon** problemi. İyi bir talep tahmini daha az stok fazlası, daha az raf boşluğu ve tatil haftalarında doğru hazırlık demek.

## 💡 Bu projeyi farklı kılan ne?

Tek bir model kurup bırakmak yerine dönem boyunca işlenen konuları **tek bir gerçek problem üzerinde deney yaparak** sınıyoruz:

| # | Araştırma sorusu | Ders |
|---|---|---|
| 1 | Dizi modelleri (1D-CNN, RNN, LSTM, GRU, Attention) düz bir MLP'den iyi mi? | Hafta 3-4, 10, 11 |
| 2 | Derin öğrenme, güçlü klasik yöntemleri (Ridge, Gradient Boosting) geçebiliyor mu? | Hafta 5 |
| 3 | Katman, nöron, öğrenme oranı, optimizer, batch, pencere, kayıp fonksiyonu sonucu nasıl etkiliyor? | Hafta 3, 4, 7 |
| 4 | Overfitting bilerek oluşturulup teşhis ve tedavi edilebiliyor mu? | Hafta 7 |
| 5 | ✨ Modelin mağaza ve departmanlar için öğrendiği **embedding'ler anlam taşıyor mu?** | Hafta 11 |
| 6 | ✨ Attention modeli tahmin yaparken **geçmişin hangi haftalarına bakıyor?** | Hafta 11 |

## 🔍 Veriden çıkan önemli bulgular

- **Yılın en çok satan haftası (2010-12-24, 80,9 M$) veri setinde "tatil" olarak işaretli değil.** `IsHoliday` Noel'den *sonraki* haftayı işaretliyor. Bu yüzden kendi **"Noel öncesi hafta"** özelliğimizi ekledik.
- Toplam satışta otokorelasyon: **1 hafta önceyle 0,34, 52 hafta önceyle 0,93.** Satışı en iyi açıklayan şey geçen yılın aynı haftası. Bu yüzden **lag-52** özelliğini ve mevsimsel naif baseline'ını ekledik.
- **MarkDown (indirim) verisi Kasım 2011'den önce tamamen boş.** Boşlukları 0 yaptık ve ayrıca "bilgi var mı?" bayrağı ekledik.
- 3331 serinin 2660'ı 143 haftanın tamamında veri içeriyor ve **toplam satışın %99,1'ini** oluşturuyor.

![Toplam satış](figures/02_toplam_satis.png)
![Yıllık mevsimsellik](figures/03_yillik_mevsimsellik.png)

## 🧠 Yöntem

### Veri hazırlama
- **Zamana göre bölme (veri sızıntısı yok):** Eğitim 2010-02 → 2012-04 (117 hafta), doğrulama 2012-05 → 2012-07 (13 hafta), test 2012-08 → 2012-10 (13 hafta, Labor Day dahil). Teste yalnızca en sonda bir kez bakılır.
- **Seri bazında ölçekleme:** Her seri kendi eğitim dönemi ortalamasına bölünür. Makro değişkenler yalnızca eğitim istatistikleriyle standardize edilir.
- **Kayan pencere:** Son 12 haftanın 14 kanalı + hedef haftanın bilinen özellikleri (tatil, yılın haftası, lag-52, planlanan indirim) → gelecek haftanın satışı. Girdi şekli `(N, 12, 14)`.

### Modeller
Bütün derin modeller **aynı gövdeyi** paylaşıyor. Yalnızca geçmişi okuyan encoder değişiyor:

```
 seq (12×14) ──► [ MLP | 1D-CNN | SimpleRNN | LSTM | GRU | CNN-LSTM | Attention ] ─┐
 bilinen özellikler (12) ───────────────────────────────────────────────────────────┤
 mağaza id ──► Embedding(45, 8) ────────────────────────────────────────────────────┼─► Dense(64) ─► Dropout ─► Dense(1)
 departman id ──► Embedding(72, 8) ─────────────────────────────────────────────────┤
 mağaza tipi + büyüklük (4) ────────────────────────────────────────────────────────┘
```

- **Baseline'lar:** naif, mevsimsel naif, son 4 hafta ortalaması, Ridge regresyon, Histogram Gradient Boosting
- **Ortak eğitim ayarları:** Adam (lr = 1e-3) ve `clipnorm=1.0`, Huber kaybı, ReLU ve He başlatma, EarlyStopping ve ReduceLROnPlateau
- **Metrikler:** MAE, RMSE ve Kaggle yarışmasının resmi metriği **WMAE** (tatil haftalarındaki hata 5 kat ağırlıklı)

### Deneyler
| Bölüm | İçerik |
|---|---|
| Model karşılaştırması | 5 baseline ve 7 derin model, aynı veri ve aynı ayarlar |
| Hiperparametre deneyleri | Her seferinde tek faktör: katman, birim, lr, optimizer, batch, pencere, kayıp, aktivasyon, one-hot/embedding (20 deney) |
| Overfitting laboratuvarı | Büyük ağ ve az veri → teşhis → erken durdurma, L2, Dropout, BatchNorm, küçük model, 5× veri |
| Embedding analizi | Departman embedding'lerinin kosinüs benzerliği ile gerçek satış profilleri arasındaki ilişki, PCA görselleştirme |
| Attention analizi | Dikkat ısı haritası ve entropi |
| Permütasyon önemi | Hangi bilgi grubu ne kadar önemli? |
| Final test ve hata analizi | Ensemble, tatil/normal hafta, mağaza tipi ve seri büyüklüğüne göre hata |

## 📊 Sonuçlar

### Final test (2012-08 → 2012-10, Labor Day dahil; teste yalnızca bir kez bakıldı)

| Model | Test WMAE | Tatil MAE | Normal MAE |
|---|---:|---:|---:|
| **Gradient Boosting (HGB)** | **1.288** | 1.405 | 1.239 |
| Ensemble (Attention + SimpleRNN + 1D-CNN) | 1.404 | 1.641 | 1.305 |
| GRU | 1.508 | 1.717 | 1.421 |
| Attention (mini-Transformer) | 1.529 | 1.795 | 1.419 |
| SimpleRNN | 1.642 | 2.181 | 1.417 |
| Ridge regresyon | 1.766 | 2.251 | 1.564 |
| Naif (geçen hafta) | 1.797 | 2.329 | 1.576 |
| LSTM | 1.826 | 2.093 | 1.715 |
| Mevsimsel naif (geçen yıl) | 1.850 | 1.956 | 1.806 |
| MLP | 1.861 | 2.019 | 1.795 |
| 1D-CNN | 1.865 | 2.446 | 1.622 |
| CNN-LSTM (hibrit) | 1.978 | 1.920 | 2.002 |

![Model karşılaştırması](figures/06_model_karsilastirma.png)

**Öne çıkanlar**
- **Sırayı gören modeller MLP'den %20–24 daha iyi** (doğrulama: Attention 1.535, SimpleRNN 1.538, MLP 2.015).
- **Gradient Boosting tüm derin modelleri geçti** ve mevsimsel naife göre hatayı **%30,4** azalttı. Doğrulama (1.305) ve test (1.288) çok yakın. Derin öğrenmede en iyi sonuç üç modelin **ensemble**'ı (1.404).
- **Hiperparametreler:** en büyük etki embedding yerine one-hot (+%60), düz SGD (+%58) ve lr=1e-4 (+%48). 3 katman %11 kötüleştirdi, embedding=32 ve batch=128 ~%3 iyileştirdi.
- **Overfitting laboratuvarı:** doğrulama hatası eğitimin 2 katı. L2 + Dropout + Erken durdurma ile **%24** iyileşme.
- **Embedding'ler anlam taşıyor:** Spearman ρ = **0,28** (p = 6,6e-48); rastgele vektör kontrolü ρ = −0,01.
- **Attention** son haftalara hafifçe daha çok bakıyor (t−1 ≈ 0,10), ama dağılım neredeyse eşit (entropi 2,47 / 2,48).

| | |
|---|---|
| ![Hiperparametre](figures/08_hiperparametre.png) | ![Overfitting](figures/10_overfitting.png) |
| ![Embedding](figures/11_departman_embedding.png) | ![Tahmin](figures/16_toplam_tahmin.png) |

Tüm deneylerin ham sonuçları: [deney_sonuclari.csv](deney_sonuclari.csv) · [final_test_sonuclari.csv](final_test_sonuclari.csv)

## 📚 Dersle bağlantı haritası

| Hafta | Konu | Projede nerede? |
|---|---|---|
| 1 | Denetimli öğrenme, araçlar | Problem tanımı (regresyon), Python/Keras |
| 2 | Tensörler, normlar, kosinüs benzerliği | `(N, T, C)` tensörü, L2, embedding benzerliği, Dropout (Bernoulli) |
| 3 | Aktivasyon ve kayıp fonksiyonları | ReLU/tanh, `Dense(1)` çıkış, MSE/MAE/Huber karşılaştırması |
| 4 | Gradyan inişi, öğrenme oranı, optimizer'lar | Adam/SGD/RMSprop, lr ve batch deneyleri, gradyan kırpma |
| 5 | ML iş akışı, klasik yöntemler | Baseline'lar, Ridge, Gradient Boosting, PCA, ensemble |
| 7 | Keras, ölçekleme, veri sızıntısı, overfitting | Zamana göre bölme, callback'ler, overfitting laboratuvarı |
| 9 | CNN | 1D-CNN'in temeli |
| 10 | 1D-CNN, RNN, LSTM, GRU | 5 dizi encoder'ı, parametre formüllerinin doğrulanması |
| 11 | Embedding, attention, Transformer | Mağaza/departman embedding'i, mini-Transformer, dikkat analizi |

## 🗂️ Proje yapısı

```
├── Walmart_Talep_Tahmini.ipynb   # Tüm çalışma (açıklamalı, adım adım)
├── figures/                      # Notebook'un ürettiği grafikler
├── data/                         # Kaggle CSV dosyaları buraya (depoda yok)
├── requirements.txt
└── README.md
```

## ▶️ Nasıl çalıştırılır?

```bash
git clone https://github.com/sudebasalan/walmart-talep-tahmini.git
cd walmart-talep-tahmini
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. Veri setini [Kaggle](https://www.kaggle.com/datasets/divyajeetthakur/walmart-sales-prediction)'dan indirip `train.csv`, `features.csv` ve `stores.csv` dosyalarını `data/` klasörüne koyun.
2. `Walmart_Talep_Tahmini.ipynb` dosyasını Jupyter ya da VS Code ile açıp baştan sona çalıştırın.
   - Tam çalıştırma CPU'da yaklaşık 1-1,5 saat sürer.
   - Kodu hızlıca denemek için ilk hücrede `FAST = True` yapın (birkaç dakika).
