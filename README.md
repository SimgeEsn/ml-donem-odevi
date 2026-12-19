# ml-donem-odevi
# BMM4111 Makine Öğrenmesi Dönem Ödevi

Tek bir veri kümesi üzerinde üç problem: sınıflandırma, regresyon ve kümeleme.

## Veri Kaynağı

**Bike Sharing Dataset** (`hour.csv`)

- 17.379 gözlem, 17 sütun (Washington D.C. Capital Bikeshare, 2011-2012 saatlik kiralama kayıtları)
- Kaggle: https://www.kaggle.com/datasets/marklvl/bike-sharing-dataset
- Orijinal kaynak: UCI Machine Learning Repository, Fanaee-T ve Gama (2013)

## Problemler

| Problem | Hedef | Modeller | Ölçüt |
|---|---|---|---|
| Sınıflandırma | `weathersit` (1: açık, 2: sisli/bulutlu, 3: yağışlı; nadir 4. sınıf 3'e katıldı) | Baseline, RandomForest, ANN (MLP) | Macro F1 |
| Regresyon | `cnt` (saatlik toplam kiralama) | Baseline, Ridge, RandomForest, ANN (MLP) | RMSE |
| Kümeleme | Yok (gözetimsiz) | K-Means (k=3) | Silhouette |

Üç görevde de `casual` ve `registered` (sızıntı), `instant` ve `dteday` (kimlik/tarih) girdi dışındadır. Bir görevin hedefi diğer görevlerde özellik olarak kullanılmamıştır.

## Çalıştırma Adımları

1. `bmm4111_donem_odevi.ipynb` dosyasını Google Colab ile aç.
2. **Runtime → Run all** de. Veri, `kagglehub` ile otomatik indirilir; ek kurulum gerekmez.
3. Defter sırasıyla şu bölümleri çalıştırır:
   1. Kütüphaneler, seed sabitleme ve veriyi yükleme
   2. Veri tanıma ve veri kalitesi kontrolü
   3. Eğitim/test bölme (stratified) ve ön işleme (Pipeline)
   4. Sınıflandırma (CV ile model seçimi, test değerlendirmesi)
   5. Regresyon (CV ile model seçimi, test değerlendirmesi)
   6. Kümeleme (dirsek ve silhouette ile k seçimi, küme profilleri)
   7. Kullanılan kütüphane sürümleri (tekrar üretilebilirlik için)

**İndirme çalışmazsa:** `hour.csv` dosyasını Kaggle sayfasından indirip Colab'a yükle ve veri yükleme hücresinde `pd.read_csv("hour.csv")` kullan.

Yerelde çalıştırmak için: `pip install pandas numpy scikit-learn matplotlib seaborn kagglehub`

## Deney Tasarımı ve Tekrar Üretilebilirlik

- Önce %80/%20 bölme yapılır (`weathersit`'e göre stratified); ön işleme (one-hot, `hum=0` için medyan doldurma, ölçekleme) `Pipeline` içinde yalnız eğitim verisinden öğrenilir.
- Model ve ayar seçimi yalnız eğitim kümesinde 5 katlı çapraz doğrulama ile yapılır; test kümesi yalnız son değerlendirmede kullanılır.
- `RANDOM_STATE = 42` bölme, çapraz doğrulama, modeller, K-Means ve silhouette örneklemesi için sabitlenmiştir.
- Kullanılan sürümler: Python 3.13.18, pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1
